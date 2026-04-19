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

        self._app = FaceAnalysis(name="buffalo_l",
                                 providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

        self._load_known_faces(known_faces_dir)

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
                    continue
                faces = self._app.get(img)
                if faces:
                    embeddings.append(faces[0].embedding)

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

    def identify(self, frame: np.ndarray, yolo_boxes) -> list[str]:  # yolo_boxes: ultralytics Boxes object; .xyxy is shape (N,4) tensor
        h, w = frame.shape[:2]
        names = []

        for xyxy in yolo_boxes.xyxy:
            x1, y1, x2, y2 = map(int, xyxy)
            x1 = max(0, x1 - 20)
            y1 = max(0, y1 - 20)
            x2 = min(w, x2 + 20)
            y2 = min(h, y2 + 20)
            crop = frame[y1:y2, x1:x2]

            faces = self._app.get(crop)
            if not faces:
                names.append("Unknown (no face)")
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
