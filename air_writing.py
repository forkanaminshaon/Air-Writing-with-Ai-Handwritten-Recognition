import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------------------------
# Load Hand Landmarker Model
# ----------------------------------
base_options = python.BaseOptions(
    model_asset_path=r"E:\Python Programming\Webcam\hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# ----------------------------------
# Webcam & Canvas
# ----------------------------------
cap = cv2.VideoCapture(0)
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

prev_x, prev_y = None, None

# ----------------------------------
# Main Loop
# ----------------------------------
while True:
    success, frame = cap.read()
    if not success:
        print("Camera not working")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, 480))

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        # Index finger tip & PIP joint
        tip = hand[8]
        pip = hand[6]

        x = int(tip.x * 640)
        y = int(tip.y * 480)

        # ✋ Draw only if index finger is UP
        if tip.y < pip.y:
            if prev_x is None:
                prev_x, prev_y = x, y

            # Smooth movement
            smooth_x = int((prev_x + x) / 2)
            smooth_y = int((prev_y + y) / 2)

            cv2.line(
                canvas,
                (prev_x, prev_y),
                (smooth_x, smooth_y),
                (0, 255, 255),
                4
            )

            prev_x, prev_y = smooth_x, smooth_y
        else:
            # Pen up
            prev_x, prev_y = None, None
    else:
        prev_x, prev_y = None, None

    # ----------------------------------
    # Merge Canvas with Webcam
    # ----------------------------------
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("Air Writing | C=Clear | Q=Quit", frame)

    key = cv2.waitKey(1)
    if key == ord('c'):
        canvas[:] = 0
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
