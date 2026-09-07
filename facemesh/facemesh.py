import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# 1. SET UP FACE LANDMARKER
# ============================================================

base_options = python.BaseOptions(
    model_asset_path="face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,

    # Detect face landmarks
    output_face_blendshapes=True,

    # Detect facial transformation matrices
    output_facial_transformation_matrixes=True,

    # Maximum number of faces
    num_faces=1,

    # Running mode
    running_mode=vision.RunningMode.VIDEO,

    # Confidence settings
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


face_landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# 2. FACE MESH CONNECTIONS
# ============================================================

# MediaPipe Tasks doesn't require the old
# mediapipe.framework or mediapipe.solutions imports.
#
# We will draw the landmark points ourselves.

def draw_face_landmarks(frame, face_landmarks):

    h, w, _ = frame.shape

    # Draw every face landmark
    for landmark in face_landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        # Make sure point is inside the image
        if 0 <= x < w and 0 <= y < h:

            cv2.circle(
                frame,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )


# ============================================================
# 3. OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()


frame_timestamp_ms = 0

prev_time = time.time()


# ============================================================
# 4. MAIN LOOP
# ============================================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Failed to read frame.")
        break


    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # Convert OpenCV image → MediaPipe image
    # --------------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # --------------------------------------------------------
    # Create increasing timestamp
    # --------------------------------------------------------

    frame_timestamp_ms += 33


    # --------------------------------------------------------
    # Detect face
    # --------------------------------------------------------

    result = face_landmarker.detect_for_video(
        mp_image,
        frame_timestamp_ms
    )


    # ========================================================
    # 5. DRAW FACE LANDMARKS
    # ========================================================

    if result.face_landmarks:

        for face_landmarks in result.face_landmarks:

            draw_face_landmarks(
                frame,
                face_landmarks
            )


    # ========================================================
    # 6. DISPLAY BLENDSHAPES
    # ========================================================
    y_position = 30

    if result.face_blendshapes:

        blendshapes = result.face_blendshapes[0]

        # Display the top 5 blendshapes
        # sorted by confidence
        top_blendshapes = sorted(
            blendshapes,
            key=lambda x: x.score,
            reverse=True
        )[:5]



        for blendshape in top_blendshapes:

            name = blendshape.category_name
            score = blendshape.score

            text = f"{name}: {score:.2f}"

            cv2.putText(
                frame,
                text,
                (10, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            y_position += 25


    # ========================================================
    # 7. DISPLAY NUMBER OF FACES
    # ========================================================

    face_count = len(result.face_landmarks)

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (10, y_position + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # 8. CALCULATE FPS
    # ========================================================

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time


    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # ========================================================
    # 9. SHOW RESULT
    # ========================================================

    cv2.imshow(
        "Face Mesh + Blendshapes",
        frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# 10. CLEAN UP
# ============================================================

cap.release()
cv2.destroyAllWindows()

face_landmarker.close()