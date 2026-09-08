from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')

# --- IMAGE mode: one-off, single picture ---
image_options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
)
image_detector = vision.HandLandmarker.create_from_options(image_options)
# result = image_detector.detect(mp_image)   # no timestamp needed

# --- VIDEO mode: ordered sequence of frames (webcam loop, video file) ---
video_options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
)
video_detector = vision.HandLandmarker.create_from_options(video_options)
# result = video_detector.detect_for_video(mp_image, frame_timestamp_ms)

# --- LIVE_STREAM mode: async, non-blocking, needs a callback ---
def on_result(result, output_image, timestamp_ms):
    print(f"Got result for frame at {timestamp_ms}ms: "
          f"{len(result.hand_landmarks)} hand(s) detected")

live_options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=on_result,
)
live_detector = vision.HandLandmarker.create_from_options(live_options)
# live_detector.detect_async(mp_image, frame_timestamp_ms)   # returns immediately
