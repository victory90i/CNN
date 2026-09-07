import cv2
import mediapipe as mp
from gesture import recognize_gesture

cap = cv2.VideoCapture(0)
frame_timestamp_ms = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to read frame.")
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    frame_timestamp_ms +=33
    result = recognize_gesture(mp_image, frame_timestamp_ms)

    if result.gestures:
        for hand_index, gestures in enumerate(result.gestures):
            top_gesture = gestures[0]
            label = top_gesture.category_name
            score = top_gesture.score
            wrist = result.hand_landmarks[hand_index][0]
            h, w, _ = frame.shape
            x = int(wrist.x * w)
            y = int(wrist.y * h)
            cv2.putText(frame, f"{label} ({score:.2f})",
                        (x, y -20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
            cv2.imshow("Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
cap.release()
cv2.destroyAllWindows()