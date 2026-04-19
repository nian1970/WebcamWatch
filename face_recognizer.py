import cv2
import numpy as np
import logging
from pathlib import Path
from insightface.app import FaceAnalysis

log = logging.getLogger("webcam_watch")


class FaceRecognizer:
    def __init__(self, known_faces_dir: Path, threshold: float = 0.6):
        self._threshold = threshold
        self._known: list[tuple[str, np.ndarray]] = []

        # Try buffalo_m first (more stable than buffalo_l)
        # If that fails, fall back to buffalo_l
        try:
            self._app = FaceAnalysis(name="buffalo_m",
                                     providers=["CPUExecutionProvider"])
            self._app.prepare(ctx_id=-1, det_size=(640, 640))
            log.info("Using buffalo_m model for face recognition")
        except Exception as e:
            log.warning(f"buffalo_m failed, trying buffalo_l: {e}")
            self._app = FaceAnalysis(name="buffalo_l",
                                     providers=["CPUExecutionProvider"])
            self._app.prepare(ctx_id=-1, det_size=(640, 640))
            log.info("Using buffalo_l model for face recognition")

        self._load_known_faces(known_faces_dir)

    def _preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image to ensure compatibility with InsightFace."""
        # Ensure BGR format and correct dtype
        if img is None:
            return None
        # Ensure uint8
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        # Ensure 3 channels
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def _load_known_faces(self, known_faces_dir: Path) -> None:
        if not known_faces_dir.exists():
            log.warning(f"Known faces directory not found: {known_faces_dir}")
            return

        for person_dir in sorted(known_faces_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            embeddings = []
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    log.warning(f"Failed to load image: {img_path}")
                    continue
                img = self._preprocess_image(img)
                if img is None:
                    continue
                try:
                    faces = self._app.get(img, max_num=1)
                    if faces:
                        embeddings.append(faces[0].embedding)
                    else:
                        log.warning(f"No face detected in: {img_path}")
                except (AttributeError, Exception) as e:
                    log.warning(f"Error processing {img_path}: {e}")
                    continue

            if embeddings:
                mean_emb = np.mean(embeddings, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                self._known.append((name, mean_emb))
                log.info(f"Loaded {len(embeddings)} image(s) for '{name}'")
            else:
                log.warning(f"No usable face images found for '{name}'")

        log.info(
            f"Face recogniser ready: {len(self._known)} known identity/identities"
        )

    def identify(self, frame: np.ndarray, yolo_boxes) -> list[str]:
        h, w = frame.shape[:2]
        names = []

        for xyxy in yolo_boxes.xyxy:
            x1, y1, x2, y2 = map(int, xyxy)
            x1 = max(0, x1 - 20)
            y1 = max(0, y1 - 20)
            x2 = min(w, x2 + 20)
            y2 = min(h, y2 + 20)
            crop = frame[y1:y2, x1:x2]
            crop = self._preprocess_image(crop)

            try:
                faces = self._app.get(crop, max_num=1)
            except (AttributeError, Exception) as e:
                log.warning(f"Error analyzing face crop: {e}")
                names.append("Unknown")
                continue

            if not faces:
                names.append("Unknown")
                continue

            emb = faces[0].embedding
            emb = emb / np.linalg.norm(emb)

            if not self._known:
                names.append("Unknown")
                continue

            similarities = [
                (name, float(np.dot(emb, known_emb)))
                for name, known_emb in self._known
            ]
            best_name, best_sim = max(similarities, key=lambda x: x[1])
            names.append(best_name if best_sim >= self._threshold else "Unknown")

        return names
