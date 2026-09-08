import cv2
import mediapipe as mp


cap= cv2.VideoCapture(0)
frame_timestamp_ms=0

while cap.isOpened():
  success, frame=cap.read()
  if not success:
    print("camera not found")
    break
  rgb_frame=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

  frame_timestamp_ms= +33
  if cv2.waitKey(1) & 0xFF == ord('q'):
    break
cap.release()
cv2.destroyAllWindows()