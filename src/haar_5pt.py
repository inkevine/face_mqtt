# src/haar_5pt.py
"""
Haar face detection + practical 5-point landmarks (MediaPipe FaceMesh).
Why this works for you:
- Haar is fast and robust on CPU.
- MediaPipe FaceMesh confirms a real face and gives stable landmarks.
- We extract ONLY 5 keypoints:left_eye, right_eye, nose_tip, mouth_left, mouth_right
- We rebuild bbox from keypoints (centered), so no "aside" offset.
- We reject Haar false positives if FaceMesh doesn't produce landmarks.
Run:
python -m src.haar_5pt
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np

_MP_IMPORT_ERROR = None
try:
    import mediapipe as mp
    try:
        # Newer mediapipe may not export `solutions` from the top-level package
        from mediapipe import solutions as mp_solutions  # type: ignore[attr-defined]
    except Exception:
        # Fallback: import the subpackage directly (works with mediapipe>=0.10.32)
        import mediapipe.solutions as mp_solutions  # type: ignore[assignment]

    # Ensure mp.solutions is available even if not attached in __init__.py
    if not hasattr(mp, "solutions"):
        mp.solutions = mp_solutions  # type: ignore[assignment]
except Exception as e:
    mp = None
    _MP_IMPORT_ERROR = e


# -------------------------
# Data
# -------------------------
@dataclass
class FaceKpsBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    kps: np.ndarray
    # (5,2) float32


# -------------------------
# Helpers
# -------------------------
def _estimate_norm_5pt(
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> np.ndarray:
    """
    Build 2x3 affine matrix that maps your 5pts to ArcFace-style template.
    kps order must be: [Leye, Reye, Nose, Lmouth, Rmouth]
    """
    k = kps_5x2.astype(np.float32)

    # ArcFace 112x112 template (InsightFace standard)
    dst = np.array(
        [
            [38.2946, 51.6963],  # left eye
            [73.5318, 51.5014],  # right eye
            [56.0252, 71.7366],  # nose
            [41.5493, 92.3655],  # left mouth
            [70.7299, 92.2041],  # right mouth
        ],
        dtype=np.float32,
    )

    out_w, out_h = int(out_size[0]), int(out_size[1])

    if (out_w, out_h) != (112, 112):
        sx = out_w / 112.0
        sy = out_h / 112.0
        dst = dst * np.array([sx, sy], dtype=np.float32)

    M, _ = cv2.estimateAffinePartial2D(k, dst, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(
            np.array([k[0], k[1], k[2]], dtype=np.float32),
            np.array([dst[0], dst[1], dst[2]], dtype=np.float32),
        )

    return M.astype(np.float32)


def align_face_5pt(
    frame_bgr: np.ndarray,
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (aligned_bgr, M)
    """
    M = _estimate_norm_5pt(kps_5x2, out_size=out_size)
    if not _warp_scale_ok(M):
        out_w, out_h = int(out_size[0]), int(out_size[1])
        blank = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        return blank, M

    out_w, out_h = int(out_size[0]), int(out_size[1])

    aligned = cv2.warpAffine(
        frame_bgr,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return aligned, M


def _clip_box_xyxy(b: np.ndarray, W: int, H: int) -> np.ndarray:
    bb = b.astype(np.float32).copy()
    bb[0] = np.clip(bb[0], 0, W - 1)
    bb[1] = np.clip(bb[1], 0, H - 1)
    bb[2] = np.clip(bb[2], 0, W - 1)
    bb[3] = np.clip(bb[3], 0, H - 1)
    return bb


def _bbox_from_5pt(
    kps: np.ndarray,
    pad_x: float = 0.55,
    pad_y_top: float = 0.85,
    pad_y_bot: float = 1.15,
) -> np.ndarray:
    """
    Build a face bbox from 5 keypoints with asymmetric padding.
    """
    k = kps.astype(np.float32)

    x_min = float(np.min(k[:, 0]))
    x_max = float(np.max(k[:, 0]))
    y_min = float(np.min(k[:, 1]))
    y_max = float(np.max(k[:, 1]))

    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)

    x1 = x_min - pad_x * w
    x2 = x_max + pad_x * w
    y1 = y_min - pad_y_top * h
    y2 = y_max + pad_y_bot * h

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _approx_5pt_from_haar_box(x: int, y: int, w: int, h: int) -> np.ndarray:
    """
    Approximate 5 keypoints from a Haar face box when FaceMesh is unavailable.
    """
    x = float(x)
    y = float(y)
    w = float(w)
    h = float(h)
    return np.array(
        [
            [x + 0.32 * w, y + 0.40 * h],  # left eye
            [x + 0.68 * w, y + 0.40 * h],  # right eye
            [x + 0.50 * w, y + 0.58 * h],  # nose tip
            [x + 0.38 * w, y + 0.74 * h],  # left mouth
            [x + 0.62 * w, y + 0.74 * h],  # right mouth
        ],
        dtype=np.float32,
    )


def _ema(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None:
        return cur.astype(np.float32)
    return (alpha * prev + (1.0 - alpha) * cur).astype(np.float32)


def _warp_scale_ok(M: np.ndarray, min_scale: float = 0.25, max_scale: float = 4.0) -> bool:
    """Reject affine transforms that would crop/zoom to the wrong region."""
    if M is None:
        return False
    sx = float(np.hypot(M[0, 0], M[0, 1]))
    sy = float(np.hypot(M[1, 0], M[1, 1]))
    scale = (sx + sy) / 2.0
    return min_scale <= scale <= max_scale


def _extract_5pt_from_landmarks(lm, W: int, H: int, use_iris: bool = True) -> np.ndarray:
    """
    Extract stable 5-point landmarks from a MediaPipe FaceMesh result.
    Prefers iris centers (468/473) when refine_landmarks is enabled.
    """
    def pt(idx):
        p = lm[idx]
        return [p.x * W, p.y * H]

    if use_iris and len(lm) > 473:
        left_eye = pt(468)
        right_eye = pt(473)
    else:
        left_eye = pt(33)
        right_eye = pt(263)

    kps = np.array(
        [
            left_eye,
            right_eye,
            pt(1),    # nose tip
            pt(61),   # mouth left
            pt(291),  # mouth right
        ],
        dtype=np.float32,
    )

    if kps[0, 0] > kps[1, 0]:
        kps[[0, 1]] = kps[[1, 0]]
    if kps[3, 0] > kps[4, 0]:
        kps[[3, 4]] = kps[[4, 3]]

    return kps


def _kps_span_ok(kps: np.ndarray, min_eye_dist: float = 12.0) -> bool:
    """
    Quick sanity filter on 5pt geometry
    """
    k = kps.astype(np.float32)
    le, re, no, lm, rm = k

    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < min_eye_dist:
        return False

    if not (lm[1] > no[1] and rm[1] > no[1]):
        return False

    return True


# -------------------------
# Detector
# -------------------------
class Haar5ptDetector:
    def __init__(
        self,
        haar_xml: Optional[str] = None,
        min_size: Tuple[int, int] = (60, 60),
        smooth_alpha: float = 0.80,
        debug: bool = True,
    ):
        self.debug = bool(debug)
        self.min_size = tuple(map(int, min_size))
        self.smooth_alpha = float(smooth_alpha)

        if haar_xml is None:
            haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(haar_xml)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {haar_xml}")

        self.mp_face_mesh = None
        if mp is not None and hasattr(mp, "solutions"):
            self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=10,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        elif self.debug:
            print(
                "[haar_5pt] MediaPipe FaceMesh unavailable in this environment; "
                "falling back to Haar-only 5pt estimation."
            )
            if _MP_IMPORT_ERROR is not None:
                print(f"[haar_5pt] mediapipe import detail: {_MP_IMPORT_ERROR}")

        self.IDX_LEFT_EYE = 33
        self.IDX_RIGHT_EYE = 263
        self.IDX_NOSE_TIP = 1
        self.IDX_MOUTH_LEFT = 61
        self.IDX_MOUTH_RIGHT = 291

        self._prev_box: Optional[np.ndarray] = None
        self._prev_kps: Optional[np.ndarray] = None

    def _haar_faces(self, gray: np.ndarray) -> np.ndarray:
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=self.min_size,
        )

        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.int32)

        return faces.astype(np.int32)

    def _facemesh_5pt_roi(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Run FaceMesh on a Haar face crop so landmarks match the detected face."""
        if self.mp_face_mesh is None:
            return None
        rh, rw = roi_bgr.shape[:2]
        if rh < 20 or rw < 20:
            return None
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        res = self.mp_face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        return _extract_5pt_from_landmarks(lm, rw, rh)

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 1) -> List[FaceKpsBox]:
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        faces = self._haar_faces(gray)
        if faces.shape[0] == 0:
            return []

        areas = faces[:, 2] * faces[:, 3]
        order = np.argsort(areas)[::-1][:max_faces]

        results: List[FaceKpsBox] = []
        for idx in order:
            x, y, w, h = faces[idx].tolist()

            if self.mp_face_mesh is None:
                kps = _approx_5pt_from_haar_box(x, y, w, h)
            else:
                mx, my = 0.25 * w, 0.35 * h
                rx1 = max(0, int(x - mx))
                ry1 = max(0, int(y - my))
                rx2 = min(W, int(x + w + mx))
                ry2 = min(H, int(y + h + my))
                kps_roi = self._facemesh_5pt_roi(frame_bgr[ry1:ry2, rx1:rx2])
                if kps_roi is None:
                    if self.debug:
                        print("[haar_5pt] FaceMesh failed on Haar ROI -> skip")
                    continue
                kps = kps_roi.copy()
                kps[:, 0] += float(rx1)
                kps[:, 1] += float(ry1)

            if not _kps_span_ok(kps, min_eye_dist=max(10.0, 0.18 * w)):
                if self.debug:
                    print("[haar_5pt] 5pt geometry sanity failed -> skip")
                continue

            box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
            box = _clip_box_xyxy(box, W, H)

            box_s = _ema(self._prev_box, box, self.smooth_alpha)
            kps_s = _ema(self._prev_kps, kps, self.smooth_alpha)

            self._prev_box = box_s.copy()
            self._prev_kps = kps_s.copy()

            x1, y1, x2, y2 = box_s.tolist()
            results.append(
                FaceKpsBox(
                    x1=int(round(x1)),
                    y1=int(round(y1)),
                    x2=int(round(x2)),
                    y2=int(round(y2)),
                    score=1.0,
                    kps=kps_s.astype(np.float32),
                )
            )

        return results

    def detect_with_mesh(self, frame_bgr: np.ndarray, max_faces: int = 1) -> Tuple[List[FaceKpsBox], Optional[any]]:
        """
        Returns (faces, mesh_results). Iterates over all FaceMesh detections.
        Haar validation is disabled to ensure robust multi-face detection even if Haar fails.
        """
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.mp_face_mesh is None:
            haar_faces = self._haar_faces(gray)
            if haar_faces.shape[0] == 0:
                return [], None
            areas = haar_faces[:, 2] * haar_faces[:, 3]
            order = np.argsort(areas)[::-1]
            haar_faces = haar_faces[order][:max_faces]
            results = []
            for x, y, w, h in haar_faces:
                kps = _approx_5pt_from_haar_box(int(x), int(y), int(w), int(h))
                box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
                box = _clip_box_xyxy(box, W, H)
                x1, y1, x2, y2 = box.tolist()
                results.append(
                    FaceKpsBox(
                        x1=int(round(x1)),
                        y1=int(round(y1)),
                        x2=int(round(x2)),
                        y2=int(round(y2)),
                        score=1.0,
                        kps=kps.astype(np.float32),
                    )
                )
            return results, None

        # Run FaceMesh on the whole image
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mp_face_mesh.process(rgb)
        
        if not res.multi_face_landmarks:
             return [], None
        
        results = []
        
        for lm_list in res.multi_face_landmarks:
            kps = _extract_5pt_from_landmarks(lm_list.landmark, W, H)
            # Check consistency with ANY Haar box
            # matched = False
            # for hf in haar_faces:
                # x, y, w, h = hf.tolist()
                # margin = 0.35
                # x1m, y1m = x - margin * w, y - margin * h
                # x2m, y2m = x + (1.0 + margin) * w, y + (1.0 + margin) * h
                
                # inside = ((kps[:, 0] >= x1m) & (kps[:, 0] <= x2m) & (kps[:, 1] >= y1m) & (kps[:, 1] <= y2m))
                # if inside.mean() >= 0.60:
                    # matched = True
                    # break
            
            # if not matched:
                # continue

            if not _kps_span_ok(kps, min_eye_dist=10.0):
                 continue

            box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
            box = _clip_box_xyxy(box, W, H)
            
            x1, y1, x2, y2 = box.tolist()
            
            fb = FaceKpsBox(
                x1=int(round(x1)), y1=int(round(y1)), x2=int(round(x2)), y2=int(round(y2)),
                score=1.0, kps=kps.astype(np.float32)
            )
            results.append(fb)
            if len(results) >= max_faces:
                break
                
        return results, res


# -------------------------
# Demo
# -------------------------
def main():
    cap = cv2.VideoCapture(1)

    det = Haar5ptDetector(
        min_size=(70, 70),
        smooth_alpha=0.80,
        debug=True,
    )

    print("Haar + 5pt (FaceMesh) test. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        faces = det.detect(frame, max_faces=1)
        vis = frame.copy()

        if faces:
            f = faces[0]
            cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), (0, 255, 0), 2)

            for x, y in f.kps.astype(int):
                cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)

            cv2.putText(
                vis,
                "OK",
                (f.x1, max(0, f.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                vis,
                "no face",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

        cv2.imshow("haar_5pt", vis)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
