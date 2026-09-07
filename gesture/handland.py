import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# 1. SET UP THE HAND LANDMARKER
# ============================================================

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

detector = vision.HandLandmarker.create_from_options(options)


# ============================================================
# 2. HAND CONNECTIONS
# ============================================================
# Each pair represents two landmarks that should be connected.

HAND_CONNECTIONS = [
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Index finger
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Middle finger
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Ring finger
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Pinky
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # Palm connections
    (5, 9),
    (9, 13),
    (13, 17),
]


# ============================================================
# 3. DRAW HAND LANDMARKS
# ============================================================

def draw_hand_landmarks(frame, hand_landmarks):
    """
    Draw the 21 MediaPipe hand landmarks
    and connect them using OpenCV.
    """

    h, w, _ = frame.shape

    # Convert normalized coordinates to pixel coordinates
    points = []

    for landmark in hand_landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        points.append((x, y))

        # Draw the landmark point
        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # Draw connections between landmarks
    for start, end in HAND_CONNECTIONS:

        if start < len(points) and end < len(points):

            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 0, 0),
                2
            )


# ============================================================
# 4. OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

frame_timestamp_ms = 0

# FPS calculation
prev_time = time.time()


# ============================================================
# 5. MAIN CAMERA LOOP
# ============================================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Failed to grab frame.")
        break

    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert OpenCV image into MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # --------------------------------------------------------
    # Create increasing timestamp
    # --------------------------------------------------------

    frame_timestamp_ms += 33

    # --------------------------------------------------------
    # Run MediaPipe Hand Landmarker
    # --------------------------------------------------------

    result = detector.detect_for_video(
        mp_image,
        frame_timestamp_ms
    )

    # --------------------------------------------------------
    # Draw detected hands
    # --------------------------------------------------------

    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

            draw_hand_landmarks(
                frame,
                hand_landmarks
            )

    # ========================================================
    # 6. DISPLAY FPS
    # ========================================================

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Display window
    cv2.imshow(
        "Hand Landmarker",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# 7. CLEAN UP
# ============================================================

cap.release()
cv2.destroyAllWindows()

detector.close()