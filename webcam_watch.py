import cv2
import time
import base64
import json
import sqlite3
import requests
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from face_recognizer import FaceRecognizer


def get_app_dir() -> Path:
    """Get the directory where the exe or script is located."""
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent
    return Path(__file__).parent


def load_config() -> dict:
    """Load config from config.txt next to exe/script, with env var overrides."""
    app_dir = get_app_dir()
    config_file = app_dir / "config.txt"

    # Defaults
    config = {
        "CAMERA_INDEX": 0,
        "LLM_URL": "http://192.168.1.11:1234/v1/chat/completions",
        "LLM_MODEL": "qwen2.5-vl-7b-instruct",
        "DB_PATH": "events.db",
        "SNAPSHOT_DIR": "snapshots",
        "COOLDOWN_SECONDS": 20,
        "MOTION_THRESHOLD": 5000,
        "YOLO_CONFIDENCE": 0.5,
        "FPS_TARGET": 3,
        "KNOWN_FACES_DIR": None,  # Required
        "FACE_THRESHOLD": 0.6,
        "ENABLE_FACE_RECOGNITION": False,
        "LOG_LEVEL": "INFO",
        "LOG_MAX_BYTES": 5 * 1024 * 1024,
        "LOG_BACKUP_COUNT": 3,
    }

    # Load from file
    if config_file.exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()

                # Type conversions
                if key in ["CAMERA_INDEX", "COOLDOWN_SECONDS", "MOTION_THRESHOLD", "LOG_MAX_BYTES", "LOG_BACKUP_COUNT"]:
                    config[key] = int(value)
                elif key in ["YOLO_CONFIDENCE", "FACE_THRESHOLD", "FPS_TARGET"]:
                    config[key] = float(value)
                elif key == "ENABLE_FACE_RECOGNITION":
                    config[key] = value.lower() in ["true", "1", "yes"]
                else:
                    config[key] = value

    # Env var overrides (prefix with WW_)
    for key, default_value in config.items():
        env_key = f"WW_{key}"
        if env_key in os.environ:
            value = os.environ[env_key]
            if isinstance(default_value, int):
                config[key] = int(value)
            elif isinstance(default_value, float):
                config[key] = float(value)
            elif isinstance(default_value, bool):
                config[key] = value.lower() in ["true", "1", "yes"]
            else:
                config[key] = value

    # Resolve KNOWN_FACES_DIR - make it absolute if relative
    if config["KNOWN_FACES_DIR"]:
        known_path = Path(config["KNOWN_FACES_DIR"])
        if not known_path.is_absolute():
            known_path = app_dir / known_path
        config["KNOWN_FACES_DIR"] = known_path

    return config


# Load configuration
CFG = load_config()

# ====== CONFIG ======
CAMERA_INDEX = CFG["CAMERA_INDEX"]
LLM_URL = CFG["LLM_URL"]
LLM_MODEL = CFG["LLM_MODEL"]
DB_PATH = CFG["DB_PATH"]
SNAPSHOT_DIR = Path(CFG["SNAPSHOT_DIR"])
COOLDOWN_SECONDS = CFG["COOLDOWN_SECONDS"]
MOTION_THRESHOLD = CFG["MOTION_THRESHOLD"]
YOLO_CONFIDENCE = CFG["YOLO_CONFIDENCE"]
FPS_TARGET = CFG["FPS_TARGET"]
KNOWN_FACES_DIR = CFG["KNOWN_FACES_DIR"]
FACE_THRESHOLD = CFG["FACE_THRESHOLD"]
ENABLE_FACE_RECOGNITION = CFG["ENABLE_FACE_RECOGNITION"]
LOG_LEVEL = getattr(logging, CFG["LOG_LEVEL"], logging.INFO)
LOG_MAX_BYTES = CFG["LOG_MAX_BYTES"]
LOG_BACKUP_COUNT = CFG["LOG_BACKUP_COUNT"]
# ====================

SNAPSHOT_DIR.mkdir(exist_ok=True)

# Validate KNOWN_FACES_DIR if face recognition is enabled
if ENABLE_FACE_RECOGNITION and not KNOWN_FACES_DIR:
    print("ERROR: ENABLE_FACE_RECOGNITION is True but KNOWN_FACES_DIR is not configured!")
    print(f"Create a 'config.txt' file next to the executable with:")
    print("  KNOWN_FACES_DIR=Known_faces")
    print("  (or use absolute path like C:\\Users\\YourName\\Faces)")
    print("\nOr set environment variable: WW_KNOWN_FACES_DIR=Known_faces")
    sys.exit(1)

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
        f"You are an expert forensic analyst specializing in detailed person description. "
        f"Person(s) detected: {identity_str}. "
        "Provide an extremely detailed description focusing ONLY on the person(s). "
        "Include EVERY detail you can observe:\n"
        "- FACE: eye color, shape, eyebrows, nose shape, mouth/lips, cheekbones, jawline, skin tone, facial hair, any scars or marks\n"
        "- HAIR: color, length, style, texture, parting, any graying\n"
        "- CLOTHING: type (shirt/pants/dress), color, pattern, fit (loose/tight), style, logos, accessories (jewelry, watches, glasses, hats)\n"
        "- BODY: estimated height/build, posture, any distinguishing features\n"
        "- ACTIONS: what they're doing (standing/sitting/walking), gestures\n"
        "Completely IGNORE backgrounds, furniture, rooms, and settings. "
        "CRITICAL: Respond with EXACTLY this JSON schema:\n"
        '{"person_count": <integer>, "description": "<detailed textual description>", "unusual_activity": <true|false>, "confidence": <float>}\n'
        "Example: {\"person_count\": 1, \"description\": \"Man approximately 40-50 years old, short graying brown hair styled neatly, rectangular wire-frame glasses, light skin with some wrinkles around eyes, medium build wearing a crisp white collared button-down shirt tucked into dark blue jeans, silver watch on left wrist, standing with hands at sides\", \"unusual_activity\": false, \"confidence\": 0.9}\n"
        "Make the description as detailed and specific as possible. Respond ONLY with valid JSON."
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
        "temperature": 0.3,
        "max_tokens": 500
    }

    try:
        r = requests.post(LLM_URL, json=payload, timeout=30)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1)

        parsed = json.loads(content)

        # Fallback: normalize different schemas to our expected format
        if "description" not in parsed:
            # Try to build description from other fields
            desc_parts = []
            if "appearance" in parsed:
                desc_parts.append(parsed["appearance"])
            if "clothing" in parsed:
                desc_parts.append(f"wearing {parsed['clothing']}")
            if "action" in parsed:
                desc_parts.append(f"({parsed['action']})")

            if desc_parts:
                parsed["description"] = ". ".join(desc_parts)
            else:
                # Last resort: use the whole JSON as description
                parsed["description"] = content

        # Ensure required fields exist with defaults
        if "person_count" not in parsed:
            parsed["person_count"] = 1
        if "unusual_activity" not in parsed:
            parsed["unusual_activity"] = False
        if "confidence" not in parsed:
            parsed["confidence"] = 0.7

        return parsed, content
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
    # Request native widescreen so the sensor isn't squeezed into 4:3 anamorphic.
    # No-op on cameras that only support 4:3 — they keep their native resolution.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    log.info(f"Camera delivering {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
             f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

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