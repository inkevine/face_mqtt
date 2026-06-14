"""
face_locking.py — Single-identity speaker lock, tracking, and evidence logging.

Locks onto one pre-enrolled speaker, ignores all other faces, and logs
recognition confidence plus motor commands for assessment evidence.
"""
import time
import argparse
import csv
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
from enum import Enum

try:
    from .haar_5pt import Haar5ptDetector, align_face_5pt
    from .recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
    from .motion_commands import (
        CENTERED,
        MOVED_LEFT,
        MOVED_RIGHT,
        STOPPED,
        command_from_face_position,
    )
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from src.haar_5pt import Haar5ptDetector, align_face_5pt
    from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
    from src.motion_commands import (
        CENTERED,
        MOVED_LEFT,
        MOVED_RIGHT,
        STOPPED,
        command_from_face_position,
    )


@dataclass
class FaceAction:
    timestamp: float
    action_type: str
    details: str
    speaker_id: str = ""
    confidence: Optional[float] = None
    motor_command: str = ""


class FaceActionDetector:
    def __init__(self):
        self.P_LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.P_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.last_blink_time = 0.0
        self.blink_cooldown = 0.8
        self.last_smile_time = 0.0
        self.smile_cooldown = 1.5
        self.eyes_open = True

    def _ear(self, lm, idxs):
        v1 = np.linalg.norm(lm[idxs[1]] - lm[idxs[5]])
        v2 = np.linalg.norm(lm[idxs[2]] - lm[idxs[4]])
        h = np.linalg.norm(lm[idxs[0]] - lm[idxs[3]])
        return (v1 + v2) / (2.0 * h + 1e-6)

    def detect(self, mp_landmarks, frame_w, frame_h) -> List[Tuple[str, str]]:
        actions = []
        now = time.time()
        coords = np.array([[p.x, p.y] for p in mp_landmarks])

        left_ear = self._ear(coords, self.P_LEFT_EYE)
        right_ear = self._ear(coords, self.P_RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2.0

        if avg_ear < 0.22:
            if self.eyes_open and (now - self.last_blink_time) > self.blink_cooldown:
                actions.append(("BLINK", "user blinked"))
                self.last_blink_time = now
            self.eyes_open = False
        else:
            self.eyes_open = True

        left_cheek = coords[234]
        right_cheek = coords[454]
        face_width = np.linalg.norm(right_cheek - left_cheek)
        mouth_l = coords[61]
        mouth_r = coords[291]
        mouth_width = np.linalg.norm(mouth_r - mouth_l)
        ratio = mouth_width / (face_width + 1e-6)
        if ratio > 0.42 and (now - self.last_smile_time) > self.smile_cooldown:
            actions.append(("SMILE", f"user smiled (ratio={ratio:.2f})"))
            self.last_smile_time = now

        return actions


class LockState(Enum):
    SEARCHING = 0
    LOCKED = 1
    RECOVERING = 2


class FaceLockSystem:
    # Require consecutive stable frames before acquiring / losing lock
    ACQUIRE_FRAMES_REQUIRED = 4
    MAX_LOST_FRAMES = 30
    RECOVERING_AFTER_FRAMES = 12
    FACE_HOLD_FRAMES = 15
    ACQUIRE_MAX_DIST = 0.55
    MAINTAIN_MAX_DIST = 0.72

    def __init__(self, target_name: str, matcher: FaceDBMatcher, detector: Haar5ptDetector):
        self.target_name = target_name
        self.matcher = matcher
        self.det = detector
        self.state = LockState.SEARCHING

        self.action_det = FaceActionDetector()
        self.history: List[FaceAction] = []

        self.lost_frames = 0
        self._acquire_streak = 0
        self._last_good_face = None
        self._hold_frames_left = 0
        self.lock_session_id = 0
        self._last_tracking_status: Optional[str] = None
        self._action_frame_skip = 0
        self.last_confidence = 0.0

        self._tracking_labels = {
            CENTERED: "face centered in frame",
            MOVED_LEFT: "speaker left of center — rotate camera left",
            MOVED_RIGHT: "speaker right of center — rotate camera right",
            STOPPED: "brief occlusion — holding position for re-acquisition",
        }

        ts = time.strftime("%Y%m%d%H%M%S")
        safe_name = "".join(c for c in target_name if c.isalnum())
        logs_dir = Path("logs")
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = logs_dir / f"{safe_name}_history_{ts}.txt"
        self.csv_file = logs_dir / f"{safe_name}_session_{ts}.csv"

        with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["timestamp", "speaker_id", "confidence", "motor_command", "lock_state", "details"]
            )

        print(f"[FaceLock] Target: {target_name}")
        print(f"[FaceLock] Text log: {self.history_file}")
        print(f"[FaceLock] CSV log:  {self.csv_file}")

    def log_action(
        self,
        atype: str,
        details: str,
        confidence: Optional[float] = None,
        motor_command: str = "",
    ):
        now = time.time()
        if atype in ("BLINK", "SMILE") and self.history:
            last = self.history[-1]
            if last.action_type == atype and (now - last.timestamp) < 1.0:
                return

        conf = confidence if confidence is not None else self.last_confidence
        act = FaceAction(
            timestamp=now,
            action_type=atype,
            details=details,
            speaker_id=self.target_name,
            confidence=conf,
            motor_command=motor_command or atype,
        )
        self.history.append(act)

        ts_str = time.strftime("%H:%M:%S", time.localtime(now))
        line = (
            f"{ts_str} | {atype} | speaker={self.target_name} | "
            f"conf={conf:.2f} | motor={motor_command or atype} | {details}\n"
        )
        with open(self.history_file, "a", encoding="utf-8") as f:
            f.write(line)

        with open(self.csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                self.target_name,
                f"{conf:.4f}",
                motor_command or atype,
                self.state.name,
                details,
            ])

    def log_tracking_status(self, status: str, confidence: float) -> None:
        if status not in self._tracking_labels:
            return
        if status == self._last_tracking_status:
            return
        self._last_tracking_status = status
        self.log_action(
            status,
            self._tracking_labels[status],
            confidence=confidence,
            motor_command=status,
        )

    def _accept_as_target(self, mr) -> bool:
        if mr.name != self.target_name:
            return False
        max_dist = (
            self.MAINTAIN_MAX_DIST
            if self.state in (LockState.LOCKED, LockState.RECOVERING)
            else self.ACQUIRE_MAX_DIST
        )
        return mr.distance <= max_dist

    def _effective_target(self, detected_target, detected_sim):
        """Keep tracking through brief missed detections while lock is active."""
        if detected_target is not None:
            self._last_good_face = detected_target
            self._hold_frames_left = self.FACE_HOLD_FRAMES
            return detected_target, detected_sim

        if (
            self._hold_frames_left > 0
            and self._last_good_face is not None
            and self.state in (LockState.LOCKED, LockState.RECOVERING)
        ):
            self._hold_frames_left -= 1
            return self._last_good_face, self.last_confidence

        return None, detected_sim

    def _match_landmarks_for_face(self, mp_res, face, frame_w, frame_h):
        if not mp_res or not mp_res.multi_face_landmarks:
            return None
        for lm_list in mp_res.multi_face_landmarks:
            nose = lm_list.landmark[1]
            nx, ny = nose.x * frame_w, nose.y * frame_h
            if face.x1 <= nx <= face.x2 and face.y1 <= ny <= face.y2:
                return lm_list.landmark
        return None

    def process_frame(self, frame: np.ndarray, embedder: ArcFaceEmbedderONNX):
        vis = frame.copy()
        H, W = vis.shape[:2]

        faces, mp_res = self.det.detect_with_mesh(frame, max_faces=5)

        detected_target = None
        detected_sim = 0.0
        has_unknown = False

        for f in faces:
            aligned, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
            emb = embedder.embed(aligned)
            mr = self.matcher.match(emb)
            is_target = self._accept_as_target(mr)

            if is_target:
                if mr.similarity > detected_sim:
                    detected_sim = mr.similarity
                    detected_target = f
            else:
                has_unknown = True
                cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), (0, 80, 255), 2)
                cv2.putText(
                    vis, "Unknown",
                    (f.x1, max(f.y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2,
                )

        if self.state == LockState.SEARCHING:
            if detected_target is not None:
                self._acquire_streak += 1
            else:
                self._acquire_streak = 0

            cv2.putText(
                vis, f"SCAN: searching for {self.target_name}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2,
            )
            if self._acquire_streak > 0:
                cv2.putText(
                    vis,
                    f"Acquiring... {self._acquire_streak}/{self.ACQUIRE_FRAMES_REQUIRED}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2,
                )

            if (
                detected_target is not None
                and self._acquire_streak >= self.ACQUIRE_FRAMES_REQUIRED
            ):
                self.state = LockState.LOCKED
                self.lost_frames = 0
                self.last_confidence = detected_sim
                self._last_tracking_status = None
                self.lock_session_id += 1
                self.log_action(
                    "LOCK_ACQUIRED",
                    f"speaker locked (sim={detected_sim:.2f})",
                    confidence=detected_sim,
                    motor_command=CENTERED,
                )

        target_face, target_sim = self._effective_target(detected_target, detected_sim)

        if self.state in (LockState.LOCKED, LockState.RECOVERING):
            if target_face is not None:
                self.lost_frames = 0
                if detected_target is not None:
                    self.last_confidence = detected_sim
                if self.state == LockState.RECOVERING and detected_target is not None:
                    self.state = LockState.LOCKED
                    self.log_action(
                        "LOCK_REACQUIRED",
                        f"speaker re-acquired after occlusion (sim={detected_sim:.2f})",
                        confidence=detected_sim,
                        motor_command=CENTERED,
                    )

                f = target_face
                held = detected_target is None
                box_color = (0, 220, 255) if held else (0, 255, 0)
                cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), box_color, 3)
                label = f"SPEAKER: {self.target_name} ({target_sim:.2f})"
                if held:
                    label += " [hold]"
                cv2.putText(
                    vis, label,
                    (f.x1, f.y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2,
                )

                cx_norm = ((f.x1 + f.x2) / 2.0) / W
                track_cmd = command_from_face_position(cx_norm)
                self.log_tracking_status(track_cmd, target_sim)

                if detected_target is not None:
                    self._action_frame_skip += 1
                    if self._action_frame_skip % 2 == 0:
                        best_lm = self._match_landmarks_for_face(mp_res, f, W, H)
                        if best_lm:
                            for atype, desc in self.action_det.detect(best_lm, W, H):
                                self.log_action(atype, desc, confidence=target_sim)
            else:
                self.lost_frames += 1
                self._acquire_streak = 0
                label = "LOCKED" if self.state == LockState.LOCKED else "RECOVERING"
                cv2.putText(
                    vis, f"{label}: {self.target_name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
                cv2.putText(
                    vis, f"LOST ({self.lost_frames}/{self.MAX_LOST_FRAMES})",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

                if self.lost_frames >= self.RECOVERING_AFTER_FRAMES:
                    if self.state != LockState.RECOVERING:
                        self.state = LockState.RECOVERING
                        self._last_tracking_status = None
                    self.log_tracking_status(STOPPED, self.last_confidence)
                if self.lost_frames > self.MAX_LOST_FRAMES:
                    self.state = LockState.SEARCHING
                    self._acquire_streak = 0
                    self._hold_frames_left = 0
                    self._last_good_face = None
                    self._last_tracking_status = None
                    self.log_action(
                        "OUT_OF_FRAME",
                        "speaker left frame — entering scan mode",
                        confidence=self.last_confidence,
                        motor_command="OUT_OF_FRAME",
                    )
                    self.log_action(
                        "LOCK_LOST",
                        "target disappeared",
                        confidence=self.last_confidence,
                        motor_command="SCAN",
                    )

        if has_unknown and self.state in (LockState.LOCKED, LockState.RECOVERING):
            cv2.putText(
                vis, "Unknown face ignored (speaker lock active)",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2,
            )

        return vis, target_face, self.state, has_unknown, target_sim


def main():
    cfg = argparse.ArgumentParser()
    cfg.add_argument("--name", type=str, default="speaker", help="Enrolled speaker to lock onto")
    args = cfg.parse_args()

    db_path = Path("data/db/face_db.npz")
    if not db_path.exists():
        print("No database found! Run: python -m src.enroll")
        return

    det = Haar5ptDetector(min_size=(70, 70), debug=False)
    embedder = ArcFaceEmbedderONNX(input_size=(112, 112))
    db = load_db_npz(db_path)
    if args.name not in db:
        print(f"Warning: '{args.name}' not in database. Available: {list(db.keys())}")

    matcher = FaceDBMatcher(db, dist_thresh=0.60)
    system = FaceLockSystem(args.name, matcher, det)

    cap = cv2.VideoCapture(1)
    print("Speaker lock test started. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        vis, _, _, _, _ = system.process_frame(frame, embedder)
        cv2.imshow("Speaker Lock Test", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
