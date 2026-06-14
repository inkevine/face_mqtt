"""
vision_node.py
AI-powered single-speaker face tracking node.

Pipeline: detect → recognize → speaker lock → track → MQTT motor commands
Topic: vision/dragonfly/movement
"""

import time
import argparse
import cv2
import json
import sys
import base64
from pathlib import Path

try:
    import paho.mqtt.client as mqtt
except Exception as e:
    mqtt = None
    _MQTT_IMPORT_ERROR = e

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.camera_util import DEFAULT_CAMERA_INDEX, open_camera
from src.haar_5pt import Haar5ptDetector
from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
from src.face_locking import FaceLockSystem, LockState
from src.motion_commands import (
    SCAN,
    CENTERED,
    STOPPED,
    OUT_OF_FRAME,
    CommandSmoother,
)

DEFAULT_BROKER = "localhost"
PORT = 1883
TEAM_ID = "dragonfly"

TOPIC_MOVEMENT = f"vision/{TEAM_ID}/movement"
TOPIC_HEARTBEAT = f"vision/{TEAM_ID}/heartbeat"


class VisionNode:
    def __init__(self, broker, port, target_name, camera_index=DEFAULT_CAMERA_INDEX):
        if mqtt is None:
            raise RuntimeError(
                f"paho-mqtt import failed: {_MQTT_IMPORT_ERROR}\n"
                "Install dependencies with: pip install -r requirements.txt"
            )

        self.camera_index = camera_index

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION1,
            client_id=f"{TEAM_ID}_vision_node",
        )

        self.client.on_connect = self.on_connect
        self.client.connect(broker, port, 60)
        self.client.loop_start()

        print("Initializing face recognition pipeline...")

        self.det = Haar5ptDetector(min_size=(70, 70), smooth_alpha=0.55)
        self.embedder = ArcFaceEmbedderONNX(input_size=(112, 112))
        self.command_smoother = CommandSmoother(confirm_frames=2)

        db_path = _PROJECT_ROOT / "data/db/face_db.npz"

        if not db_path.exists():
            print(f"ERROR: Face DB not found at {db_path}. Run: python -m src.enroll")
            sys.exit(1)

        db = load_db_npz(db_path)

        if target_name not in db:
            print(f"WARNING: '{target_name}' not in database. Available: {list(db.keys())}")

        self.matcher = FaceDBMatcher(db, dist_thresh=0.60)
        self.system = FaceLockSystem(target_name, self.matcher, self.det)

        self.running = True
        self.last_heartbeat = 0
        self.last_publish_time = 0

        self.mqtt_topic = TOPIC_MOVEMENT

        self._snapshot_session = -1

        self.last_status = CENTERED
        self.last_pub_status = None
        self.last_pub_locked = None
        self.last_pub_unknown = None

        self._out_of_frame_sent = False
        self.verbose = False

    def on_connect(self, client, userdata, flags, rc):
        print(f"Connected to MQTT broker (rc={rc})")
        self.publish_heartbeat()

    def publish_heartbeat(self):
        payload = {
            "node": "pc_vision",
            "status": "ONLINE",
            "timestamp": time.time(),
        }

        self.client.publish(TOPIC_HEARTBEAT, json.dumps(payload))

    def publish_movement(
        self,
        status,
        confidence=0.0,
        target=None,
        locked=False,
        face_image=None,
        unknown_detected=False,
    ):
        payload = {
            "status": status,
            "confidence": round(float(confidence), 4),
            "target": target,
            "locked": locked,
            "unknown_detected": unknown_detected,
            "timestamp": time.time(),
        }

        if face_image is not None:
            _, buffer = cv2.imencode(
                ".jpg",
                face_image,
                [cv2.IMWRITE_JPEG_QUALITY, 60],
            )

            payload["face_image"] = base64.b64encode(buffer).decode("utf-8")

        self.client.publish(self.mqtt_topic, json.dumps(payload))

        if self.verbose:
            print(f"MQTT → {status} conf={confidence:.2f} locked={locked}")

    def _should_publish(self, status, locked, unknown_detected, face_crop, now):
        changed = (
            status != self.last_pub_status
            or locked != self.last_pub_locked
            or unknown_detected != self.last_pub_unknown
            or face_crop is not None
        )

        if locked and status not in (SCAN, OUT_OF_FRAME):
            keepalive_s = 0.5
        else:
            keepalive_s = 1.0

        due = (now - self.last_publish_time) >= keepalive_s

        return changed or due

    def _motor_command(self, lock_state, target_face, frame_w, confidence):
        """
        Convert lock state and face position into a motor command.
        """

        if lock_state == LockState.SEARCHING:
            return SCAN

        # Important fix:
        # RECOVERING means the system recently had the face.
        # Do not command search immediately.
        if lock_state == LockState.RECOVERING:
            return CENTERED

        if lock_state == LockState.LOCKED:
            if target_face:
                cx_norm = ((target_face.x1 + target_face.x2) / 2.0) / frame_w
                return self.command_smoother.update(cx_norm)

            if self.last_status != SCAN:
                return self.last_status

            return STOPPED

        return SCAN

    def run(self):
        cap = open_camera(self.camera_index)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print(f"Vision node started — speaker lock: {self.system.target_name}")
        print(f"Publishing to {TOPIC_MOVEMENT}")
        print("Commands: MOVED_LEFT | MOVED_RIGHT | CENTERED | STOPPED | SCAN | OUT_OF_FRAME")

        while self.running:
            ret, frame = cap.read()

            if not ret:
                print("Camera read failed.")
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            vis, target_face, lock_state, has_unknown, confidence = self.system.process_frame(
                frame,
                self.embedder,
            )

            face_crop = None
            status = self._motor_command(lock_state, target_face, width, confidence)

            if lock_state == LockState.SEARCHING:
                self.command_smoother.reset()

                if not self._out_of_frame_sent:
                    if self.last_pub_status not in (None, SCAN):
                        status = OUT_OF_FRAME
                        self._out_of_frame_sent = True
                    else:
                        status = SCAN

            elif lock_state in (LockState.LOCKED, LockState.RECOVERING):
                self._out_of_frame_sent = False

            if (
                lock_state in (LockState.LOCKED, LockState.RECOVERING)
                and target_face
                and self._snapshot_session != self.system.lock_session_id
            ):
                x1 = max(0, int(target_face.x1) - 20)
                y1 = max(0, int(target_face.y1) - 20)
                x2 = min(width, int(target_face.x2) + 20)
                y2 = min(height, int(target_face.y2) + 20)

                face_crop = frame[y1:y2, x1:x2]

                self._snapshot_session = self.system.lock_session_id

                print("Face snapshot captured for dashboard")

            if status not in (SCAN, OUT_OF_FRAME):
                self.last_status = status

            is_locked = lock_state in (LockState.LOCKED, LockState.RECOVERING)
            now = time.time()

            if self._should_publish(status, is_locked, has_unknown, face_crop, now):
                self.publish_movement(
                    status=status,
                    confidence=confidence,
                    target=self.system.target_name,
                    locked=is_locked,
                    face_image=face_crop,
                    unknown_detected=has_unknown,
                )

                self.last_publish_time = now
                self.last_pub_status = status
                self.last_pub_locked = is_locked
                self.last_pub_unknown = has_unknown

            if now - self.last_heartbeat > 5:
                self.publish_heartbeat()
                self.last_heartbeat = now

            cv2.imshow("Vision Node — Speaker Lock", vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.client.loop_stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Single-speaker face tracking with MQTT servo control"
    )

    parser.add_argument(
        "--broker",
        type=str,
        default=DEFAULT_BROKER,
        help="MQTT broker IP/hostname",
    )

    parser.add_argument(
        "--name",
        type=str,
        default="speaker",
        help="Enrolled speaker name",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help="Camera index",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every MQTT publish",
    )

    args = parser.parse_args()

    node = VisionNode(
        args.broker,
        PORT,
        args.name,
        camera_index=args.camera,
    )

    node.verbose = args.verbose
    node.run()