import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options  = vision.GestureRecognizerOptions(
    base_options =base_options,
    running_mode = vision.RunningMode.VIDEO,
    num_hands = 2,
)
recognizer = vision.GestureRecognizer.create_from_options(options)
def recognize_gesture(mp_image, frame_timestamp_ms):
    result = recognizer.recognize_for_video(mp_image, frame_timestamp_ms)
                                            
    return result


