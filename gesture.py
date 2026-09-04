import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)
frame_timestamp_ms = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    frame_timestamp_ms += 33
    result = recognizer.recognize_for_video(mp_image, frame_timestamp_ms)

    if result.gestures:
        for hand_index, gestures in enumerate(result.gestures):
            top_gesture = gestures[0]  # highest-confidence guess
            label = top_gesture.category_name
            score = top_gesture.score

            # Find a landmark to anchor the text near the hand (e.g., wrist)
            wrist = result.hand_landmarks[hand_index][0]
            h, w, _ = frame.shape
            x, y = int(wrist.x * w), int(wrist.y * h)

            cv2.putText(frame, f"{label} ({score:.2f})", (x, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Gesture Recognizer", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()