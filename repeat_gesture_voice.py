"""
Standalone REPEAT gesture recognizer with voice feedback.

Gesture:
  1. Show one hand with the index finger extended and the other
     three fingers folded.
  2. Move the index fingertip in approximately one complete circle.
  3. The application displays REPEAT! and speaks:
     "Let's do it again!"

Controls:
  Q - quit

Requirements (install in your active virtual environment):
  pip install opencv-python mediapipe pyttsx3 pywin32

Model:
  Place hand_landmarker.task in the models folder beside this file,
  or update MODEL_PATH below.
"""

import cv2
import math
import time
import queue
import threading
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import pyttsx3


# -------------------- CONFIGURATION --------------------

MODEL_PATH = r"models\hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 1

VOICE_MESSAGE = "Let's do it again!"

# Circular-motion detection settings.
HISTORY_SECONDS = 4.0
MIN_SAMPLES = 12
MIN_RADIUS = 0.018          # Normalized image coordinates.
MIN_ROTATION_DEG = 255      # Nearly one full circle.
MIN_DIRECTION_CONSISTENCY = 0.65
MIN_PATH_LENGTH = 0.10      # Normalized fingertip path length.
MAX_RADIUS_VARIATION = 0.65
GESTURE_COOLDOWN = 1.5
DISPLAY_SECONDS = 1.5


# -------------------- VOICE OUTPUT --------------------

speech_queue = queue.Queue()


def speech_worker():
    """Use Windows SAPI directly; keep one voice object for all messages."""
    pythoncom = None
    voice = None

    try:
        import pythoncom as com
        import win32com.client

        pythoncom = com
        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = 0
        voice.Volume = 100

        while True:
            message = speech_queue.get()
            try:
                if message is None:
                    return
                print(f"Speaking: {message}")
                # Synchronous speech in this worker only. The camera thread
                # remains independent and can continue processing frames.
                voice.Speak(message)
            except Exception as exc:
                print(f"Speech error: {exc}")
            finally:
                speech_queue.task_done()

    except Exception as exc:
        print(f"Could not initialize Windows SAPI voice: {exc}")
        print("Check that pywin32 is installed in this virtual environment.")

    finally:
        voice = None
        if pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass


speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()


def speak_repeat():
    speech_queue.put(VOICE_MESSAGE)


# -------------------- HAND-POSE HELPERS --------------------

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_index_only_pose(hand):
    """Index extended; middle, ring and little fingers folded."""
    wrist = hand[0]

    index_extended = distance(hand[8], wrist) > distance(hand[6], wrist) * 1.03

    other_fingers_folded = all(
        distance(hand[tip], wrist) < distance(hand[pip], wrist) * 1.18
        for tip, pip in ((12, 10), (16, 14), (20, 18))
    )

    return index_extended and other_fingers_folded


# -------------------- REPEAT CIRCULAR-MOTION DETECTOR --------------------

class RepeatGestureDetector:
    def __init__(self):
        self.points = deque()
        self.last_trigger_time = -GESTURE_COOLDOWN
        self.detected_until = 0.0
        self.last_rotation = 0.0
        self.last_consistency = 0.0
        self.last_radius = 0.0
        self.status = "SHOW INDEX FINGER"

    def reset_tracking(self, clear_metrics=False):
        self.points.clear()
        if clear_metrics:
            self.last_rotation = 0.0
            self.last_consistency = 0.0
            self.last_radius = 0.0

    def update(self, hand, now):
        """
        Add the index fingertip sample and check whether its recent path
        forms a nearly complete, consistently directed circle.
        Returns True only on a newly recognized REPEAT gesture.
        """
        if not is_index_only_pose(hand):
            self.reset_tracking()
            self.status = "SHOW INDEX-ONLY POSE"
            return False

        tip = hand[8]
        self.points.append((now, float(tip.x), float(tip.y)))

        while self.points and now - self.points[0][0] > HISTORY_SECONDS:
            self.points.popleft()

        if now - self.last_trigger_time < GESTURE_COOLDOWN:
            remaining = GESTURE_COOLDOWN - (now - self.last_trigger_time)
            self.status = f"COOLDOWN {remaining:.1f}s"
            return False

        if len(self.points) < MIN_SAMPLES:
            self.status = f"DRAW ONE CIRCLE ({len(self.points)}/{MIN_SAMPLES})"
            return False

        xs = [p[1] for p in self.points]
        ys = [p[2] for p in self.points]

        # The average fingertip position approximates the circle center.
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)

        radii = [
            math.hypot(x - center_x, y - center_y)
            for x, y in zip(xs, ys)
        ]
        mean_radius = sum(radii) / len(radii)

        if mean_radius < MIN_RADIUS:
            self.status = "MAKE A LARGER CIRCLE"
            return False

        radius_std = math.sqrt(
            sum((r - mean_radius) ** 2 for r in radii) / len(radii)
        )
        radius_variation = radius_std / mean_radius

        # Unwrap successive angles to measure total rotation and whether
        # movement proceeds consistently in one direction.
        angles = [
            math.atan2(y - center_y, x - center_x)
            for x, y in zip(xs, ys)
        ]

        signed_rotation = 0.0
        total_angular_motion = 0.0

        for previous, current in zip(angles, angles[1:]):
            delta = (current - previous + math.pi) % (2 * math.pi) - math.pi

            # Ignore implausibly large jumps caused by tracking glitches.
            if abs(delta) > math.radians(75):
                continue

            signed_rotation += delta
            total_angular_motion += abs(delta)

        rotation_deg = abs(math.degrees(signed_rotation))
        direction_consistency = (
            abs(signed_rotation) / total_angular_motion
            if total_angular_motion > 0 else 0.0
        )

        path_length = sum(
            math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            for i in range(1, len(xs))
        )

        self.last_rotation = rotation_deg
        self.last_consistency = direction_consistency
        self.last_radius = mean_radius

        circle_shape_ok = radius_variation <= MAX_RADIUS_VARIATION
        rotation_ok = rotation_deg >= MIN_ROTATION_DEG
        direction_ok = direction_consistency >= MIN_DIRECTION_CONSISTENCY
        movement_ok = path_length >= MIN_PATH_LENGTH

        if circle_shape_ok and rotation_ok and direction_ok and movement_ok:
            self.last_trigger_time = now
            self.detected_until = now + DISPLAY_SECONDS
            self.status = "REPEAT DETECTED!"
            self.reset_tracking()
            return True

        self.status = (
            f"ROT: {rotation_deg:.0f}/{MIN_ROTATION_DEG} deg | "
            f"CIRCLE: {'OK' if circle_shape_ok else 'KEEP CIRCULAR'}"
        )
        return False


# -------------------- MAIN APPLICATION --------------------

def main():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.45,
    )

    landmarker = vision.HandLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Could not open camera.")
        landmarker.close()
        speech_queue.put(None)
        return

    detector = RepeatGestureDetector()
    start_time = time.monotonic()
    last_timestamp_ms = 0

    print("=" * 55)
    print("REPEAT DYNAMIC GESTURE RECOGNITION")
    print("Show one index finger and draw one complete circle.")
    print('Voice output: "Let\'s do it again!"')
    print("Draw a relaxed circle; clockwise or counter-clockwise is accepted.")
    print("Press Q to quit.")
    print("=" * 55)

    try:
        cv2.namedWindow("REPEAT Gesture", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("REPEAT Gesture", 1000, 700)

        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((now - start_time) * 1000)
            timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            hands = result.hand_landmarks or []

            triggered = False

            if hands:
                hand = hands[0]

                # Draw hand connections and landmarks.
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (17, 18), (18, 19), (19, 20),
                    (0, 17)
                ]
                for start_id, end_id in connections:
                    start = hand[start_id]
                    end = hand[end_id]
                    p1 = (int(start.x * width), int(start.y * height))
                    p2 = (int(end.x * width), int(end.y * height))
                    cv2.line(frame, p1, p2, (0, 220, 0), 2)

                for landmark in hand:
                    point = (int(landmark.x * width), int(landmark.y * height))
                    cv2.circle(frame, point, 3, (0, 0, 255), -1)

                tip_x = int(hand[8].x * width)
                tip_y = int(hand[8].y * height)
                cv2.circle(frame, (tip_x, tip_y), 9, (255, 0, 255), -1)

                triggered = detector.update(hand, now)

                if triggered:
                    print("REPEAT detected - voice command queued.")
                    speak_repeat()

            else:
                detector.reset_tracking()
                detector.status = "NO HAND"

            # Draw current status and detection feedback.
            cv2.putText(
                frame, "GESTURE: REPEAT",
                (25, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 255), 2
            )

            cv2.putText(
                frame, f"STATUS: {detector.status}",
                (25, 80), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"ROTATION: {detector.last_rotation:.0f} deg",
                (25, 115), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"DIRECTION CONSISTENCY: {detector.last_consistency:.2f}",
                (25, 145), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 0), 2
            )

            if now < detector.detected_until:
                cv2.putText(
                    frame, "REPEAT!",
                    (25, height - 55), cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, (0, 255, 0), 4
                )

            cv2.imshow("REPEAT Gesture", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()

        # Stop the speech worker cleanly.
        speech_queue.put(None)
        speech_thread.join(timeout=3.0)

        print("REPEAT gesture application closed.")


if __name__ == "__main__":
    main()
