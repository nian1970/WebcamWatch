import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from pathlib import Path
from face_recognizer import FaceRecognizer

# ====== CONFIG ======
CAMERA_INDEX = 0
KNOWN_FACES_DIR = Path(__file__).parent / "Known_faces"
FACE_THRESHOLD = 0.6
DISPLAY_WIDTH = 420           # 4:3 display box (width)
DISPLAY_HEIGHT = 315          # 4:3 display box (height)
WARMUP_INTERVAL_MS = 500
RESPONSE_DURATION_MS = 10000
LIVENESS_FRAMES = 3           # frames sampled for liveness check
LIVENESS_INTERVAL_MS = 800    # ms between samples (total wait ~1.6s)
LIVENESS_THRESHOLD = 50.0     # mean per-pixel variance; below = likely static photo
# ====================


def doorbell_response(name: str) -> str:
    if name.startswith("Unknown (no face)"):
        return "Please face the camera and remove anything covering your face."
    if name == "Unknown":
        return "Please wait by the door — someone will be with you shortly."
    return f"Hello {name}, welcome in! The door will open in a moment."


class DoorbellApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("WebcamWatch — Doorbell")
        self.geometry("700x450")
        self.resizable(False, False)

        self._current_frame = None
        self._reset_job = None
        self._liveness_frames = []

        print("Loading face recogniser...")
        self._recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
        print("Ready.")

        self._cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")
        # Request native widescreen so the sensor isn't squeezed into 4:3 anamorphic.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._build_ui()
        self._init_placeholder()
        self._warmup_camera()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        self._camera_label = ctk.CTkLabel(self, text="Press Verify to capture image",
                                          text_color="gray")
        self._camera_label.grid(row=0, column=0, padx=(10, 5), pady=10, sticky="nsew")

        right = ctk.CTkFrame(self)
        right.grid(row=0, column=1, padx=(5, 10), pady=10, sticky="nsew")
        right.grid_rowconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=0)
        right.grid_columnconfigure(0, weight=1)

        self._response_box = ctk.CTkTextbox(
            right, font=("Arial", 14), wrap="word", state="disabled"
        )
        self._response_box.grid(row=0, column=0, padx=10, pady=(10, 5), sticky="nsew")
        self._set_response("Waiting for visitor...")

        self._verify_btn = ctk.CTkButton(
            right,
            text="🔔 Verify Identity",
            font=("Arial", 15, "bold"),
            height=50,
            command=self._on_verify,
        )
        self._verify_btn.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="ew")

    def _set_response(self, text: str):
        self._response_box.configure(state="normal")
        self._response_box.delete("1.0", "end")
        self._response_box.insert("1.0", text)
        self._response_box.configure(state="disabled")

    def _init_placeholder(self):
        black = Image.new("RGB", (DISPLAY_WIDTH, DISPLAY_HEIGHT), color=(30, 30, 30))
        self._placeholder = ImageTk.PhotoImage(black)
        self._camera_label.configure(image=self._placeholder,
                                     text="Press Verify to capture image",
                                     text_color="gray")
        self._camera_label.image = self._placeholder

    def _warmup_camera(self):
        ret, frame = self._cap.read()
        if ret:
            self._current_frame = frame
        self.after(WARMUP_INTERVAL_MS, self._warmup_camera)

    def _show_captured_frame(self, frame):
        # Center-crop source to the display aspect, then scale to fill the box.
        h, w = frame.shape[:2]
        target_aspect = DISPLAY_WIDTH / DISPLAY_HEIGHT
        src_aspect = w / h

        if src_aspect > target_aspect:
            new_w = int(round(h * target_aspect))
            x0 = (w - new_w) // 2
            frame = frame[:, x0:x0 + new_w]
        elif src_aspect < target_aspect:
            new_h = int(round(w / target_aspect))
            y0 = (h - new_h) // 2
            frame = frame[y0:y0 + new_h, :]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((DISPLAY_WIDTH, DISPLAY_HEIGHT), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self._camera_label.configure(image=photo, text="")
        self._camera_label.image = photo

    def _on_verify(self):
        if self._current_frame is None:
            return
        self._verify_btn.configure(state="disabled")
        self._set_response("Please look into the camera...")
        self._liveness_frames = []
        self._collect_liveness_frame()

    def _collect_liveness_frame(self):
        ret, frame = self._cap.read()
        self._liveness_frames.append(frame if (ret and frame is not None) else self._current_frame)
        if len(self._liveness_frames) < LIVENESS_FRAMES:
            self.after(LIVENESS_INTERVAL_MS, self._collect_liveness_frame)
        else:
            self._do_recognition()

    def _is_live(self, frames) -> bool:
        crops = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            y1, y2 = h // 3, 2 * h // 3
            x1, x2 = w // 3, 2 * w // 3
            crops.append(gray[y1:y2, x1:x2].astype(np.float32))
        stack = np.stack(crops, axis=0)
        return float(np.var(stack, axis=0).mean()) >= LIVENESS_THRESHOLD

    def _do_recognition(self):
        try:
            frame = self._liveness_frames[-1]
            self._show_captured_frame(frame)

            if not self._is_live(self._liveness_frames):
                self._set_response("Live face not detected — please present yourself in person.")
                self._schedule_reset()
                return

            h, w = frame.shape[:2]

            class FakeBoxes:
                # Full-frame box — doorbell assumes person is present, no YOLO needed.
                xyxy = np.array([[0, 0, w, h]], dtype=np.float32)

            names = self._recogniser.identify(frame, FakeBoxes())
            name = names[0] if names else "Unknown (no face)"
            self._set_response(doorbell_response(name))
            self._schedule_reset()
        except Exception:
            self._set_response("Recognition error — please try again.")
            self._verify_btn.configure(state="normal")

    def _schedule_reset(self):
        if self._reset_job is not None:
            self.after_cancel(self._reset_job)
        self._reset_job = self.after(RESPONSE_DURATION_MS, self._reset_response)

    def _reset_response(self):
        self._reset_job = None
        self._set_response("Waiting for visitor...")
        self._camera_label.configure(image=self._placeholder,
                                     text="Press Verify to capture image",
                                     text_color="gray")
        self._camera_label.image = self._placeholder
        self._verify_btn.configure(state="normal")

    def _on_close(self):
        self._cap.release()
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = DoorbellApp()
    app.mainloop()
