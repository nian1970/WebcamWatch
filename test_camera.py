import cv2

cap = cv2.VideoCapture(0)  # 0 = default camera, try 1 or 2 if nothing
if not cap.isOpened():
    print("Camera not found")
    exit()

ret, frame = cap.read()
if ret:
    cv2.imwrite("test.jpg", frame)
    print(f"Captured {frame.shape}")
cap.release()