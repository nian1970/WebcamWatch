import cv2
import time
import base64
import json
import sqlite3
import requests
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from face_recognizer import FaceRecognizer

# ====== CONFIG ======
CAMERA_INDEX = 0
LLM_URL = "http://192.168.1.11:1234/v1/chat/completions"
LLM_MODEL = "qwen2.5-vl-7b-instruct"  # adjust to match LM Studio model name
DB_PATH = "events.db"
SNAPSHOT_DIR = Path("snapshots")
COOLDOWN_SECONDS = 20          # don't re-trigger LLM more often than this
MOTION_THRESHOLD = 5000        # pixels of change to consider "motion"
YOLO_CONFIDENCE = 0.5
FPS_TARGET = 3                 # process ~3 frames per second
KNOWN_FACES_DIR = Path(r"C:\MyFolder\Projects\WebcamWatch\Known_faces")  # set this to your folder
FACE_THRESHOLD = 0.6  # cosine similarity; raise to be stricter, lower to be more lenient
ENABLE_FACE_RECOGNITION = False  # set True to enable face ID in background monitor
LOG_LEVEL = logging.INFO
LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MB per log file
LOG_BACKUP_COUNT = 3             # keep .log, .log.1, .log.2, .log.3
# ====================

SNAPSHOT_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        RotatingFileHandler("webcam_watch.log", maxBytes=LOG_MAX_BYTES,
                            backupCount=LOG_BACKUP_COUNT, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("webcam_watch")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            person_count INTEGER,
            description TEXT,
            unusual_activity INTEGER,
            confidence REAL,
            snapshot_path TEXT,
            raw_response TEXT
        )
    """)
    conn.commit()
    try:
        conn.execute("ALTER TABLE events ADD COLUMN person_name TEXT")
        conn.commit()
    except sqlite3.OperationalError:
        pass  # column already exists
    return conn


def encode_frame_base64(frame):
    """Encode BGR frame as base64 JPEG."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode("utf-8")


def build_identity_string(names: list[str]) -> str:
    """Build a human-readable identity string from detected face names."""
    from collections import Counter
    known = [n for n in names if not n.startswith("Unknown")]
    unknown_count = len(names) - len(known)

    parts = []
    if known:
        for name, count in Counter(known).items():
            parts.append(f"{name} ({count} detections)" if count > 1 else name)
    if unknown_count == 1:
        parts.append("1 unidentified person")
    elif unknown_count > 1:
        parts.append(f"{unknown_count} unidentified persons")

    return " and ".join(parts) if parts else "unknown"


def call_llm(frame_b64, identity_str="unknown"):
    """Ask Qwen2.5-VL to describe what it sees, returning structured JSON."""
    prompt = (
        f"You are a security camera analyst. "
        f"The following person(s) were detected: {identity_str}. "
        "Analyze this image and respond "
        "ONLY with valid JSON, no markdown fences, no commentary. Schema:\n"
        "{\n"
        '  "person_count": <integer>,\n'
        '  "description": "<short sentence describing scene>",\n'
        '  "unusual_activity": <true|false>,\n'
        '  "confidence": <float 0.0-1.0>\n'
        "}"
    )

    payload = {
        "model": LLM_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}
            ]
        }],
        "temperature": 0.2,
        "max_tokens": 300
    }

    try:
        r = requests.post(LLM_URL, json=payload, timeout=30)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1)
        return json.loads(content), content
    except Exception as e:
        log.error(f"LLM call failed: {e}")
        return None, None


def save_event(conn, data, raw, snapshot_path, person_name=""):
    conn.execute("""
        INSERT INTO events
        (timestamp, person_count, description, unusual_activity,
         confidence, snapshot_path, raw_response, person_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(timespec="seconds"),
        data.get("person_count", 0),
        data.get("description", ""),
        1 if data.get("unusual_activity") else 0,
        float(data.get("confidence", 0.0)),
        str(snapshot_path),
        raw,
        person_name
    ))
    conn.commit()


def main():
    log.info("Starting WebcamWatch service")
    conn = init_db()

    log.info("Loading YOLOv8n...")
    yolo = YOLO("yolov8n.pt")  # auto-downloads on first run

    recogniser = None
    if ENABLE_FACE_RECOGNITION:
        log.info("Loading face recogniser...")
        recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)  # DirectShow on Windows
    if not cap.isOpened():
        log.error("Cannot open camera")
        return

    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=40, detectShadows=False
    )

    last_llm_call = 0
    frame_interval = 1.0 / FPS_TARGET

    log.info("Service running. Press Ctrl+C to stop.")
    try:
        while True:
            loop_start = time.time()
            ret, frame = cap.read()
            if not ret:
                log.warning("Frame grab failed")
                time.sleep(1)
                continue

            # Stage 1: cheap motion check
            fg_mask = bg_sub.apply(frame)
            motion_pixels = cv2.countNonZero(fg_mask)

            if motion_pixels > MOTION_THRESHOLD:
                # Stage 2: confirm it's a person with YOLO
                results = yolo(frame, classes=[0], verbose=False,
                               conf=YOLO_CONFIDENCE)
                persons = results[0].boxes
                if persons is not None and len(persons) > 0:
                    now = time.time()
                    if now - last_llm_call >= COOLDOWN_SECONDS:
                        log.info(f"Person detected ({len(persons)} box(es)). "
                                 "Calling LLM...")
                        last_llm_call = now

                        # Save snapshot
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_path = SNAPSHOT_DIR / f"{stamp}.jpg"
                        cv2.imwrite(str(snap_path), frame)

                        # Stage 3: face recognition + LLM analysis
                        b64 = encode_frame_base64(frame)
                        if ENABLE_FACE_RECOGNITION and recogniser is not None:
                            names = recogniser.identify(frame, persons)
                            identity_str = build_identity_string(names)
                            person_name = ", ".join(names)
                            log.info(f"Identity: {identity_str}")
                        else:
                            identity_str = "unknown"
                            person_name = ""

                        parsed, raw = call_llm(b64, identity_str)
                        if parsed:
                            log.info(f"LLM: {parsed.get('description')} "
                                     f"(unusual={parsed.get('unusual_activity')})")
                            save_event(conn, parsed, raw, snap_path, person_name)
                        else:
                            log.warning("LLM returned no parseable result")

            # Throttle to target FPS
            elapsed = time.time() - loop_start
            sleep_for = frame_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    except KeyboardInterrupt:
        log.info("Stopping...")
    finally:
        cap.release()
        conn.close()
        log.info("Stopped cleanly")


if __name__ == "__main__":
    main()