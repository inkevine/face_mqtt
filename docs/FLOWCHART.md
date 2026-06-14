# Face Tracking & Command Generation — Flowcharts

This document describes the **Recognize → Track → Command** pipeline for the BENAX single-speaker camera tracking system.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph PC["PC — Vision Pipeline"]
        CAM[USB Camera]
        DET[Face Detection<br/>Haar + MediaPipe 5pt]
        REC[Face Recognition<br/>ArcFace ONNX]
        LOCK[Speaker Lock<br/>Single Identity]
        TRK[Position Tracking<br/>Horizontal Error]
        CMD[Command Generator<br/>Deadband + Smoothing]
        LOG[Evidence Logger<br/>CSV + Text]
        CAM --> DET --> REC --> LOCK --> TRK --> CMD
        LOCK --> LOG
        CMD --> LOG
    end

    subgraph NET["Network"]
        MQTT[(Mosquitto MQTT<br/>:1883)]
    end

    subgraph EDGE["Embedded"]
        ESP[ESP8266<br/>MQTT Subscriber]
        SRV[Servo Motor<br/>D5 / GPIO14]
        ESP --> SRV
    end

    subgraph UI["Monitoring"]
        BE[Node.js Backend]
        DASH[Web Dashboard]
        BE --> DASH
    end

    CMD -->|vision/dragonfly/movement| MQTT
    MQTT --> ESP
    MQTT --> BE
```

---

## 2. Recognize → Track → Command Pipeline (Per Frame)

```mermaid
flowchart TD
    START([New Camera Frame]) --> FLIP[Mirror frame for natural view]
    FLIP --> DETECT[Detect faces<br/>Haar cascade + FaceMesh landmarks]

    DETECT --> ANY{Faces<br/>detected?}
    ANY -->|No| STATECHK

    ANY -->|Yes| LOOP[For each detected face]
    LOOP --> ALIGN[Align face 5-point<br/>112×112 crop]
    ALIGN --> EMBED[ArcFace embedding]
    EMBED --> MATCH{Cosine similarity<br/>≥ threshold?}
    MATCH -->|No| UNKNOWN[Mark as Unknown<br/>Orange box — ignored]
    MATCH -->|Yes| NAMCHK{Name == enrolled<br/>speaker?}
    NAMCHK -->|No| UNKNOWN
    NAMCHK -->|Yes| TARGET[Select as target face<br/>Record confidence]

    UNKNOWN --> NEXT{More faces?}
    TARGET --> NEXT
    NEXT -->|Yes| LOOP
    NEXT -->|No| STATECHK

    STATECHK{Current lock<br/>state?}

    STATECHK -->|SEARCHING| FOUND{Target face<br/>found?}
    FOUND -->|Yes| ACQUIRE[LOCK_ACQUIRED<br/>State → LOCKED]
    FOUND -->|No| PUBSCAN[Publish SCAN]

    STATECHK -->|LOCKED| VISIBLE{Target visible<br/>this frame?}
    VISIBLE -->|Yes| POS[Compute cx_norm = face_center / frame_width]
    POS --> DEAD{cx_norm in<br/>0.40 – 0.60?}
    DEAD -->|Yes| PUBCTR[Publish CENTERED]
    DEAD -->|No, left| PUBLEFT[Publish MOVED_LEFT]
    DEAD -->|No, right| PUBRIGHT[Publish MOVED_RIGHT]

    VISIBLE -->|No| LOST[Increment lost_frames]
    LOST --> TOL{lost_frames<br/>≤ 5?}
    TOL -->|Yes| RECOV[State → RECOVERING<br/>Publish STOPPED]
    TOL -->|No| TOL2{lost_frames<br/>> 10?}
    TOL2 -->|Yes| OOF[OUT_OF_FRAME logged<br/>State → SEARCHING<br/>Publish SCAN]
    TOL2 -->|No| RECOV

    STATECHK -->|RECOVERING| REACQ{Target<br/>reappeared?}
    REACQ -->|Yes| RELOCK[LOCK_REACQUIRED<br/>State → LOCKED]
    REACQ -->|No| RECOV

    ACQUIRE --> POS
    RELOCK --> POS
    PUBSCAN --> MQTTPUB[Publish JSON to MQTT]
    PUBCTR --> MQTTPUB
    PUBLEFT --> MQTTPUB
    PUBRIGHT --> MQTTPUB
    RECOV --> MQTTPUB
    OOF --> MQTTPUB

    MQTTPUB --> LOGWRITE[Write to logs/<br/>CSV + text history]
    LOGWRITE --> END([Next frame])
```

---

## 3. Speaker Lock State Machine

```mermaid
stateDiagram-v2
    [*] --> SEARCHING : System start

    SEARCHING --> LOCKED : Enrolled speaker detected\n(LOCK_ACQUIRED)
    SEARCHING --> SEARCHING : No match\n(publish SCAN)

    LOCKED --> LOCKED : Target visible\n(MOVED_LEFT / MOVED_RIGHT / CENTERED)
    LOCKED --> RECOVERING : Target briefly lost\n(≤ 5 frames, publish STOPPED)
    LOCKED --> SEARCHING : Target lost > 10 frames\n(OUT_OF_FRAME, publish SCAN)

    RECOVERING --> LOCKED : Target reappears\n(LOCK_REACQUIRED)
    RECOVERING --> RECOVERING : Still occluded\n(publish STOPPED)
    RECOVERING --> SEARCHING : Lost > 10 frames\n(OUT_OF_FRAME)
```

---

## 4. Horizontal Tracking & Deadband

```mermaid
flowchart LR
    subgraph Frame["Camera Frame (640 px)"]
        direction LR
        L["← Left edge<br/>cx_norm = 0.0"]
        DBL["Deadband start<br/>cx_norm = 0.40"]
        C["Center<br/>cx_norm = 0.50"]
        DBR["Deadband end<br/>cx_norm = 0.60"]
        R["Right edge →<br/>cx_norm = 1.0"]
        L --- DBL --- C --- DBR --- R
    end

    subgraph Commands["Motor Commands"]
        ML[MOVED_LEFT<br/>Pan camera left]
        CT[CENTERED / STOPPED<br/>Hold position]
        MR[MOVED_RIGHT<br/>Pan camera right]
    end

    DBL -.->|cx < 0.40| ML
    DBL -.->|0.40 ≤ cx ≤ 0.60| CT
    DBR -.->|cx > 0.60| MR
```

**Smoothing**: Commands are published on change or periodic keepalive (0.5 s while locked, 1.0 s while searching) to reduce jitter and keep the ESP8266 watchdog fed.

---

## 5. MQTT Command Flow to Servo

```mermaid
sequenceDiagram
    participant VN as Vision Node (PC)
    participant MQ as Mosquitto MQTT
    participant ESP as ESP8266
    participant SV as Servo (D5)

    VN->>MQ: publish movement JSON
    MQ->>ESP: vision/dragonfly/movement

    alt MOVED_LEFT
        ESP->>SV: currentAngle -= 3°
    else MOVED_RIGHT
        ESP->>SV: currentAngle += 3°
    else CENTERED / STOPPED
        ESP->>SV: hold angle
    else SCAN / OUT_OF_FRAME
        ESP->>SV: sweep 0° ↔ 180°
    end

    Note over ESP,SV: Watchdog: if no tracking cmd for 2s → auto SCAN sweep

    ESP->>MQ: heartbeat every 5s
    VN->>MQ: heartbeat every 5s
```

---

## 6. Enrollment Pipeline (One-Time Setup)

```mermaid
flowchart TD
    START([Start Enrollment]) --> NAME[Enter speaker name]
    NAME --> CAM[Open USB camera]
    CAM --> CAP[Capture 10–30 samples<br/>SPACE or auto-capture]
    CAP --> VAR[Varied angles & expressions]
    VAR --> DET[Haar face detection]
    DET --> MESH[MediaPipe 5-point landmarks]
    MESH --> ALIGN[Align to 112×112]
    ALIGN --> ARC[ArcFace ONNX embedding]
    ARC --> MORE{≥ 10 samples?}
    MORE -->|No| CAP
    MORE -->|Yes| MEAN[Mean embedding<br/>L2-normalize]
    MEAN --> SAVE[(Save face_db.npz<br/>+ optional JPG crops)]
    SAVE --> DONE([Ready for speaker lock])
```

---

## 7. Evidence Logging Flow

```mermaid
flowchart LR
    EV[Recognition / Tracking Event] --> TXT["logs/<name>_history_<ts>.txt"]
    EV --> CSV["logs/<name>_session_<ts>.csv"]

    subgraph Fields["CSV Columns"]
        F1[timestamp]
        F2[speaker_id]
        F3[confidence]
        F4[motor_command]
        F5[lock_state]
        F6[details]
    end

    CSV --- Fields
```

**Logged events include**: `LOCK_ACQUIRED`, `LOCK_REACQUIRED`, `LOCK_LOST`, `OUT_OF_FRAME`, `MOVED_LEFT`, `MOVED_RIGHT`, `CENTERED`, `STOPPED`, `BLINK`, `SMILE`.

---

## 8. Multi-Face Scenario (Assessment Demo)

```mermaid
flowchart TD
    FRAME[Frame with 2+ faces] --> DET[Detect all faces]
    DET --> F1[Face A — enrolled speaker]
    DET --> F2[Face B — audience member]

    F1 --> MATCH1[Match → kevine ✓]
    F2 --> MATCH2[No match → Unknown]

    MATCH1 --> LOCK[Lock onto Face A only]
    MATCH2 --> IGNORE[Draw orange Unknown box<br/>Do NOT track]

    LOCK --> TRACK[Track Face A position]
    IGNORE --> TRACK
    TRACK --> CMD[Generate motor commands<br/>based on Face A only]
```

This ensures the camera follows the **pre-enrolled speaker** even when other people are visible.
