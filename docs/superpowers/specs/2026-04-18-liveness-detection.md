# Liveness Detection — Design Decisions
**Date:** 2026-04-18
**Project:** WebcamWatch — Doorbell GUI
**Status:** Option A implemented; B and C deferred

---

## Problem

When a visitor presses "Verify Identity", the camera captures a frame and runs face recognition. Without liveness detection, someone could hold up a printed photo or a phone showing a picture of a known person and be granted access.

---

## Implemented: Option A — Frame Variance Heuristic

**Approach:** On button press, capture 3 frames spaced 800ms apart (~1.6s total). Compute pixel-wise variance across the 3 frames in the center third of the image (grayscale). If mean variance is below `LIVENESS_THRESHOLD = 50.0`, reject as non-live.

**Why it works for printed photos:** A still printed photo has near-zero frame-to-frame variance. Real faces have natural micro-movements from breathing and slight head shifts.

**Known limitation — phone/tablet screens:** Phone screens have a refresh rate (60–120Hz) that creates visible flicker in camera frames. This artificial variance registers as "movement", causing the check to pass even for a photo displayed on a screen. Option A will **not** catch phone spoofing.

**Threshold tuning:** `LIVENESS_THRESHOLD = 50.0` in `doorbell_gui.py` config block.
- Lower the value if real faces are incorrectly rejected.
- Raise the value if printed photos slip through.

**Dependencies:** None beyond what is already installed (OpenCV, NumPy).

---

## Deferred: Option B — InsightFace Anti-Spoofing Model

**Approach:** InsightFace ships a separate anti-spoofing model (`minivision_se_resnet50`) that does single-frame texture analysis. It detects the flat, uniformly-lit surface characteristic of both printed photos and digital screens, regardless of motion.

**Why it catches phone screens:** Texture analysis looks at surface properties, not temporal movement. A screen has a distinct flat-lit texture signature that differs from real skin.

**Implementation outline:**
1. Download `minivision_se_resnet50` weights (~10MB) from the InsightFace model zoo.
2. Load alongside `buffalo_l` in `FaceRecognizer.__init__` using `insightface.model_zoo.get_model()`.
3. In `identify()`, crop the face region and run the anti-spoofing model before cosine similarity matching. If score below threshold, return `"Unknown (spoof)"`.
4. Add a response message in `doorbell_gui.py`: `"Spoofing attempt detected — access denied."`

**Why deferred:** Adds a model download and setup step. Option A is sufficient for the current home doorbell use case where phone spoofing is not a primary concern.

---

## Deferred: Option C — Blink Detection

**Approach:** Use facial landmark detection (e.g., MediaPipe Face Mesh or dlib) to detect eye aspect ratio over the ~1.6s window. Require at least one blink before accepting.

**Why it would work:** A printed photo or static screen image has fixed eye positions — eyes never close. A real person will typically blink within 1–2 seconds.

**Drawbacks:**
- Adds MediaPipe or dlib as a dependency.
- Requires the person to be facing the camera squarely and at a reasonable distance.
- People can hold their eyes open for 1–2 seconds, potentially defeating it.
- More complex to implement and tune than A or B.

**Why deferred:** Higher complexity and dependency cost for marginal improvement over Option B, which is simpler and more robust.

---

## Summary

| Option | Catches printed photo | Catches phone screen | Dependencies | Status |
|--------|----------------------|---------------------|--------------|--------|
| A — Frame variance | Yes (if still) | No | None | **Implemented** |
| B — InsightFace anti-spoofing | Yes | Yes | InsightFace model download | Deferred |
| C — Blink detection | Yes | Yes (mostly) | MediaPipe or dlib | Deferred |
