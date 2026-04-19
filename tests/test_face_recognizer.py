import cv2
import numpy as np
from pathlib import Path
from face_recognizer import FaceRecognizer

KNOWN_FACES_DIR = Path(r"C:\MyFolder\Projects\WebcamWatch\Known_faces")  # same as webcam_watch.py
CAMERA_INDEX = 0  # same as webcam_watch.py

# ---- Unit test: build_identity_string ----
import sys
sys.path.insert(0, ".")
from webcam_watch import build_identity_string

assert build_identity_string(["Alice"]) == "Alice"
assert build_identity_string(["Alice", "Alice"]) == "Alice (2 detections)"
assert build_identity_string(["Unknown"]) == "1 unidentified person"
assert build_identity_string(["Unknown", "Unknown"]) == "2 unidentified persons"
assert build_identity_string(["Alice", "Unknown"]) == "Alice and 1 unidentified person"
print("build_identity_string: all assertions passed")

# ---- Integration test: load known faces ----
print("\nLoading face recogniser...")
recogniser = FaceRecognizer(KNOWN_FACES_DIR)

# ---- Integration test: identify from webcam frame ----
print("\nCapturing frame from camera...")
cap = cv2.VideoCapture(CAMERA_INDEX)
for _ in range(10):  # discard early frames so exposure can settle
    cap.read()
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not capture frame — check CAMERA_INDEX")
    exit(1)

cv2.imwrite("test_face.jpg", frame)
print("Frame saved to test_face.jpg")

# Simulate a YOLO Boxes object covering the full frame
h, w = frame.shape[:2]

class FakeBoxes:
    def __init__(self):
        self.xyxy = np.array([[0, 0, w, h]], dtype=np.float32)

names = recogniser.identify(frame, FakeBoxes())
print(f"\nRecognition result: {names}")
print(f"Identity string: {build_identity_string(names)}")
