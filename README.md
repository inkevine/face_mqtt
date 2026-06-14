# AI-Powered Single-Speaker Face Recognition & Camera Tracking

**BENAX Technologies Ltd — Integrated Assessment**

A PC-based vision system that locks onto one pre-enrolled speaker, ignores other faces, and drives a servo-mounted camera over MQTT via an ESP8266.

## Features (Assessment Spec)

| Feature | Status |
|---------|--------|
| Speaker enrollment (10–30 samples → embedding) | ✅ `src/enroll.py` |
| Single-identity recognition (speaker lock) | ✅ `src/face_locking.py` |
| Face tracking → motor commands | ✅ `src/vision_node.py` |
| MQTT motor control on ESP8266 | ✅ `esp8266/vision_servo/` |
| Re-acquisition after occlusion | ✅ RECOVERING state |
| Evidence logging (ID, confidence, timestamps, commands) | ✅ `logs/` folder |

## Motor Commands

`MOVED_LEFT` · `MOVED_RIGHT` · `CENTERED` · `STOPPED` · `SCAN` · `OUT_OF_FRAME`

## Quick Start

```powershell
pip install -r requirements.txt
cd backend && npm install && cd ..

# 1. Enroll speaker
python -m src.enroll

# 2. Terminal 1 — MQTT broker
mosquitto -c mosquitto.conf

# 3. Terminal 2 — Backend
cd backend && npm start

# 4. Terminal 3 — Vision node
python src/vision_node.py --broker localhost --name YOUR_NAME

# 5. Browser
# http://localhost:8080
```

## Documentation

| Document | Contents |
|----------|----------|
| **[SYSTEM_GUIDE.md](SYSTEM_GUIDE.md)** | Hardware wiring, how to run, implementation plan, troubleshooting |
| **[docs/FLOWCHART.md](docs/FLOWCHART.md)** | Recognize → Track → Command pipeline flowcharts |
| **[guides.txt](guides.txt)** | Copy-paste demo commands for presentation day |

## Architecture

```
Webcam → Vision Node (Python) → MQTT → ESP8266 → Servo
                              ↓
                         Backend → Dashboard (WebSocket)
```

## MQTT Topics

- `vision/dragonfly/movement` — motor commands (JSON)
- `vision/dragonfly/heartbeat` — system health

## Project Structure

```
src/
  enroll.py           Speaker enrollment
  face_locking.py     Single-identity lock + logging
  vision_node.py      Main runtime
  motion_commands.py  Command vocabulary
  recognize.py        ArcFace recognition
  haar_5pt.py         Detection + alignment
esp8266/vision_servo/ Arduino firmware (servo on D5)
backend/              MQTT → WebSocket relay
dashboard/            Live web monitor
logs/                 Session evidence (CSV + text)
models/               embedder_arcface.onnx (not in repo)
data/db/              face_db.npz (created by enrollment)
```

## Requirements

- Python 3.10+, Node.js 18+, Mosquitto
- USB camera, ESP8266, SG90 servo, 2-DOF mount
- ArcFace ONNX model in `models/embedder_arcface.onnx`

See **[SYSTEM_GUIDE.md](SYSTEM_GUIDE.md)** for full hardware wiring and assessment checklist.
