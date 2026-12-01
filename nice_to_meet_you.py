import os
import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join('models', 'hand_landmarker.task')

if not os.path.exists(MODEL_PATH):
    print('Model not found:', MODEL_PATH)
    raise SystemExit(1)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
Options = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

opts = Options(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.30,
    min_hand_presence_confidence=0.30,
    min_tracking_confidence=0.30,
)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Could not open webcam')
    raise SystemExit(1)

start = time.time()
frame_count = 0
with HandLandmarker.create_from_options(opts) as landmarker:
    print('Two-hand test started. Press Q to quit.')
    while True:
        ok, frame = cap.read()
        if not ok:
            print('Frame read failed')
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, ts)
        hands = result.hand_landmarks or []
        count = len(hands)
        cv2.putText(frame, f'HANDS DETECTED: {count}/2', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
        for i, hand in enumerate(hands):
            xs = [p.x for p in hand]
            ys = [p.y for p in hand]
            x1, y1 = int(min(xs) * frame.shape[1]), int(min(ys) * frame.shape[0])
            x2, y2 = int(max(xs) * frame.shape[1]), int(max(ys) * frame.shape[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'Hand {i+1}', (x1, max(25, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            for p in hand:
                cv2.circle(frame, (int(p.x*frame.shape[1]), int(p.y*frame.shape[0])), 2, (0, 255, 255), -1)
        cv2.imshow('Two Hand Detection Test - Q to quit', frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
            break
cap.release()
cv2.destroyAllWindows()
