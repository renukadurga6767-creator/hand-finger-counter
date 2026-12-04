import cv2
import mediapipe as mp
import math
import time
import queue
import threading
import pythoncom
import win32com.client

# ------------------------------------------------------------
# Custom two-hand "TO" gesture recognizer
#
# Dominant hand:
#   - Index finger points vertically upward.
#   - Other fingers are folded.
#
# Non-dominant hand:
#   - Index finger points horizontally toward the vertical index.
#   - Other fingers are folded.
#   - Move this fingertip until it touches or nearly touches
#     the dominant index fingertip.
#
# The roles are identified from finger orientation, not from
# anatomical left/right handedness.
# ------------------------------------------------------------

MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0

# Tune these if your camera distance or hand size differs.
NEAR_TOUCH_DISTANCE = 0.055   # normalized image-coordinate distance
HOLD_NEAR_SECONDS = 0.20
MIN_APPROACH_CHANGE = 0.008   # separation reduction between frames
COOLDOWN_SECONDS = 2.0

speech_queue = queue.Queue(maxsize=5)


def distance_xy(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def index_only_pose(hand):
    """Index extended; middle, ring and pinky folded."""
    wrist = hand[0]

    index_extended = (
        distance_xy(hand[8], wrist) > distance_xy(hand[6], wrist) * 1.03
    )
    middle_folded = (
        distance_xy(hand[12], wrist) < distance_xy(hand[10], wrist) * 1.18
    )
    ring_folded = (
        distance_xy(hand[16], wrist) < distance_xy(hand[14], wrist) * 1.18
    )
    pinky_folded = (
        distance_xy(hand[20], wrist) < distance_xy(hand[18], wrist) * 1.18
    )
    return index_extended and middle_folded and ring_folded and pinky_folded


def finger_orientation(hand):
    """Return the index direction using MCP-to-tip landmarks."""
    dx = hand[8].x - hand[5].x
    dy = hand[8].y - hand[5].y
    return dx, dy


def find_vertical_index(hands):
    """Find the hand whose index finger points upward in the image."""
    candidates = []
    for hand in hands:
        if not index_only_pose(hand):
            continue

        dx, dy = finger_orientation(hand)
        # Image y increases downward, so upward means dy is negative.
        if dy < 0 and abs(dx) < abs(dy) * 0.55:
            candidates.append(hand)

    return candidates[0] if len(candidates) == 1 else None


def find_horizontal_index(hands, vertical_hand):
    """Find the other hand whose index points horizontally toward the vertical tip."""
    vertical_tip = vertical_hand[8]
    candidates = []

    for hand in hands:
        if hand is vertical_hand or not index_only_pose(hand):
            continue

        dx, dy = finger_orientation(hand)

        # Horizontal means x movement is dominant over y movement.
        if abs(dx) < abs(dy) * 1.5:
            continue

        # The horizontal fingertip must point toward the vertical fingertip.
        horizontal_tip = hand[8]
        if (vertical_tip.x - horizontal_tip.x) * dx <= 0:
            continue

        candidates.append(hand)

    return candidates[0] if len(candidates) == 1 else None


def speech_worker():
    """Run Windows SAPI in its own COM-initialized thread."""
    pythoncom.CoInitialize()
    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        while True:
            phrase = speech_queue.get()
            try:
                if phrase is None:
                    return
                speaker.Speak(phrase)
            finally:
                speech_queue.task_done()
    finally:
        pythoncom.CoUninitialize()


def queue_speech(phrase):
    try:
        speech_queue.put_nowait(phrase)
    except queue.Full:
        pass


def main():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    voice_thread = threading.Thread(target=speech_worker, daemon=True)
    voice_thread.start()

    previous_gap = None
    approach_detected = False
    near_start = None
    last_trigger = 0.0
    timestamp_ms = 0

    print("TO gesture recognizer started.")
    print("1. One hand: index finger vertical and pointing upward.")
    print("2. Other hand: index finger horizontal, pointing toward it.")
    print("3. Move the horizontal fingertip to touch the vertical fingertip.")
    print("Press Q to quit.")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("ERROR: Could not read webcam frame.")
                    break

                # Mirror the preview. MediaPipe coordinates match this frame.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp_ms = max(timestamp_ms + 1, int(time.time() * 1000))
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                hands = result.hand_landmarks or []

                h, w, _ = frame.shape

                # Draw landmarks and index-finger directions for debugging.
                for hand in hands:
                    for point in hand:
                        cv2.circle(
                            frame,
                            (int(point.x * w), int(point.y * h)),
                            3, (0, 220, 0), -1
                        )
                    cv2.line(
                        frame,
                        (int(hand[5].x * w), int(hand[5].y * h)),
                        (int(hand[8].x * w), int(hand[8].y * h)),
                        (255, 180, 0), 3
                    )

                status = "Show both hands: one vertical, one horizontal"

                vertical_hand = find_vertical_index(hands)
                horizontal_hand = None

                if vertical_hand is not None:
                    horizontal_hand = find_horizontal_index(hands, vertical_hand)

                if vertical_hand is not None and horizontal_hand is not None:
                    vertical_tip = vertical_hand[8]
                    horizontal_tip = horizontal_hand[8]

                    gap = distance_xy(vertical_tip, horizontal_tip)

                    p_vertical = (
                        int(vertical_tip.x * w),
                        int(vertical_tip.y * h)
                    )
                    p_horizontal = (
                        int(horizontal_tip.x * w),
                        int(horizontal_tip.y * h)
                    )

                    # Line between the two index fingertips.
                    cv2.line(
                        frame, p_vertical, p_horizontal,
                        (255, 0, 255), 3
                    )

                    if previous_gap is not None:
                        if previous_gap - gap >= MIN_APPROACH_CHANGE:
                            approach_detected = True

                    if gap <= NEAR_TOUCH_DISTANCE:
                        if near_start is None:
                            near_start = time.time()

                        status = "Fingertips touching - hold"
                        if (
                            approach_detected
                            and time.time() - near_start >= HOLD_NEAR_SECONDS
                            and time.time() - last_trigger >= COOLDOWN_SECONDS
                        ):
                            print("TO")
                            queue_speech("to")
                            last_trigger = time.time()
                            status = "TO DETECTED!"
                            approach_detected = False
                            near_start = None
                    else:
                        near_start = None
                        if approach_detected:
                            status = "Move horizontal index toward vertical index"
                        else:
                            status = "Move horizontal index toward vertical index"

                    previous_gap = gap

                    cv2.putText(
                        frame,
                        f"Fingertip gap: {gap:.3f}",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 0), 2
                    )

                else:
                    previous_gap = None
                    approach_detected = False
                    near_start = None

                    if vertical_hand is None:
                        status = "Point one index finger vertically upward"
                    else:
                        status = "Point the other index finger horizontally toward it"

                color = (0, 255, 0) if status == "TO DETECTED!" else (0, 220, 255)
                cv2.putText(
                    frame, status, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2
                )

                cv2.imshow("TO - Two-Hand Gesture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        queue_speech(None)
        voice_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
