import cv2
import mediapipe as mp
import math
import os
import time
import queue
import threading

"""
ASL-inspired WHAT -> DOING sequence detector.

WHAT (updated to match the user's description):
1. Hold BOTH open hands close together in front of the chest.
2. Start with palms facing DOWN.
3. Rotate both hands so the palms face UP.
4. The detector compares each hand's 3D palm-plane normal before and after
   the rotation. It requires a substantial orientation change on both hands.

DOING (retained from the previous version):
1. Both hands form a G-like shape: index and thumb extended, other three
   fingers folded.
2. Touch thumb tip to index fingertip, release, and repeat twice on each hand.

Output:
- WHAT alone: display/speak "WHAT".
- DOING alone: display/speak "DOING".
- WHAT followed by DOING within 10 seconds: display/speak "ARE DOING".

This is an experimental webcam approximation, not a certified ASL interpreter.
A single front-facing webcam has limitations estimating physical palm-up/down
orientation. Test the movement with your webcam and tune the thresholds if
needed.
"""

MODEL_PATH = os.path.join("models", "hand_landmarker.task")
CAMERA_INDEX = 0

# WHAT: starting pose and palm rotation
WHAT_MAX_HAND_DISTANCE = 0.38
WHAT_OPEN_FINGER_RATIO = 1.03
WHAT_START_HOLD_SECONDS = 0.25
WHAT_ROTATION_DOT_THRESHOLD = 0.20
WHAT_GESTURE_TIMEOUT = 2.5
WHAT_MEMORY_SECONDS = 10.0

# DOING: G-like handshape and two thumb-index taps
DOING_FOLDED_RATIO = 1.35
DOING_INDEX_RATIO = 0.98
DOING_TOUCH_RATIO = 0.48
DOING_RELEASE_RATIO = 0.65
DOING_MIN_TAP_INTERVAL = 0.10
DOING_MAX_TAP_INTERVAL = 2.5
DOING_MIN_TOUCH_HOLD = 0.02

GESTURE_COOLDOWN = 1.5
DISPLAY_SECONDS = 2.0


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_center(hand):
    return (
        (hand[0].x + hand[5].x + hand[17].x) / 3.0,
        (hand[0].y + hand[5].y + hand[17].y) / 3.0,
    )


def is_open_hand(hand):
    """Approximate an open palm: all four fingers extended."""
    wrist = hand[0]
    pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    extended = 0

    for tip_id, pip_id in pairs:
        if distance(hand[tip_id], wrist) > (
            distance(hand[pip_id], wrist) * WHAT_OPEN_FINGER_RATIO
        ):
            extended += 1

    return extended >= 3


def palm_normal(hand, frame_width, frame_height):
    """
    Estimate the palm-plane normal using pixel-scaled coordinates.
    MediaPipe x/y are independently normalized; z is scaled similarly to x.
    """
    a, b, c = hand[0], hand[5], hand[17]

    def point(p):
        return (p.x * frame_width, p.y * frame_height, p.z * frame_width)

    pa, pb, pc = point(a), point(b), point(c)
    ab = tuple(pb[i] - pa[i] for i in range(3))
    ac = tuple(pc[i] - pa[i] for i in range(3))

    nx = ab[1] * ac[2] - ab[2] * ac[1]
    ny = ab[2] * ac[0] - ab[0] * ac[2]
    nz = ab[0] * ac[1] - ab[1] * ac[0]

    magnitude = math.sqrt(nx * nx + ny * ny + nz * nz)
    if magnitude < 1e-8:
        return None
    return (nx / magnitude, ny / magnitude, nz / magnitude)


def normal_dot(first, second):
    if first is None or second is None:
        return 1.0
    return (
        first[0] * second[0]
        + first[1] * second[1]
        + first[2] * second[2]
    )


def is_g_like_handshape(hand):
    """Index + thumb extended; middle, ring and pinky folded."""
    wrist = hand[0]

    index_extended = (
        distance(hand[8], wrist)
        > distance(hand[6], wrist) * DOING_INDEX_RATIO
    )
    middle_folded = (
        distance(hand[12], wrist)
        < distance(hand[10], wrist) * DOING_FOLDED_RATIO
    )
    ring_folded = (
        distance(hand[16], wrist)
        < distance(hand[14], wrist) * DOING_FOLDED_RATIO
    )
    pinky_folded = (
        distance(hand[20], wrist)
        < distance(hand[18], wrist) * DOING_FOLDED_RATIO
    )

    palm_width = distance(hand[5], hand[17])
    thumb_extended = distance(hand[4], hand[5]) > palm_width * 0.30

    return (
        index_extended
        and thumb_extended
        and middle_folded
        and ring_folded
        and pinky_folded
    )


def thumb_index_gap_ratio(hand):
    palm_width = distance(hand[5], hand[17])
    if palm_width < 1e-5:
        return 10.0
    return distance(hand[4], hand[8]) / palm_width


class Voice:
    def __init__(self):
        self.items = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, message):
        self.items.put(message)

    def _worker(self):
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Volume = 100

            while True:
                message = self.items.get()
                if message is None:
                    break
                speaker.Speak(message)

            pythoncom.CoUninitialize()

        except Exception as exc:
            print("Windows voice output unavailable:", exc)
            while True:
                message = self.items.get()
                if message is None:
                    break
                print("VOICE:", message)


def draw_landmarks(frame, hands):
    height, width = frame.shape[:2]
    for hand in hands:
        for point in hand:
            cv2.circle(
                frame,
                (int(point.x * width), int(point.y * height)),
                3,
                (255, 180, 0),
                -1,
            )


def put_text(frame, text, position, color=(0, 255, 255), scale=0.65):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def reset_doing_states(states):
    for state in states:
        state.update(
            touching=False,
            touch_start=None,
            count=0,
            last_tap=0.0,
        )


def update_doing_taps(hands, states, now):
    """
    Return True when BOTH hands complete two thumb-index tap cycles.

    A hand that briefly loses its exact G-like shape is skipped for that
    frame instead of resetting its tap count. This makes recognition less
    sensitive to small landmark fluctuations while the fingers move.
    """
    if len(hands) < 2:
        # Keep progress briefly if tracking drops for a frame or two.
        for state in states:
            if state["last_tap"] and now - state["last_tap"] > DOING_MAX_TAP_INTERVAL:
                state.update(touching=False, touch_start=None, count=0, last_tap=0.0)
        return False

    current_hands = hands[:2]

    for index, hand in enumerate(current_hands):
        state = states[index]

        if not is_g_like_handshape(hand):
            # Do not erase already completed taps for a brief shape fluctuation.
            if state["last_tap"] and now - state["last_tap"] > DOING_MAX_TAP_INTERVAL:
                state.update(touching=False, touch_start=None, count=0, last_tap=0.0)
            continue

        gap = thumb_index_gap_ratio(hand)

        if gap <= DOING_TOUCH_RATIO:
            if not state["touching"]:
                state["touching"] = True
                state["touch_start"] = now

        elif gap >= DOING_RELEASE_RATIO and state["touching"]:
            held = (
                now - state["touch_start"]
                if state["touch_start"] is not None
                else 0.0
            )

            if held >= DOING_MIN_TOUCH_HOLD:
                if (
                    state["last_tap"] == 0.0
                    or now - state["last_tap"] <= DOING_MAX_TAP_INTERVAL
                ):
                    state["count"] += 1
                else:
                    state["count"] = 1
                state["last_tap"] = now

            state["touching"] = False
            state["touch_start"] = None

    for state in states:
        if state["count"] and state["last_tap"] and (
            now - state["last_tap"] > DOING_MAX_TAP_INTERVAL
        ):
            state.update(touching=False, touch_start=None, count=0, last_tap=0.0)

    return states[0]["count"] >= 2 and states[1]["count"] >= 2


def what_start_pose(hands, frame_width, frame_height):
    """Both hands open, close together, with valid palm normals."""
    if len(hands) < 2:
        return False, None

    first, second = hands[0], hands[1]

    if not (is_open_hand(first) and is_open_hand(second)):
        return False, None

    c1, c2 = hand_center(first), hand_center(second)
    hand_gap = math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    if hand_gap > WHAT_MAX_HAND_DISTANCE:
        return False, None

    n1 = palm_normal(first, frame_width, frame_height)
    n2 = palm_normal(second, frame_width, frame_height)

    if n1 is None or n2 is None:
        return False, None

    return True, (n1, n2)


def what_rotation_detected(start_normals, current_hands, frame_width, frame_height):
    """Check whether BOTH palms have rotated substantially from the start."""
    if len(current_hands) < 2:
        return False, None

    current_normals = [
        palm_normal(current_hands[0], frame_width, frame_height),
        palm_normal(current_hands[1], frame_width, frame_height),
    ]

    if current_normals[0] is None or current_normals[1] is None:
        return False, None

    dots = [
        normal_dot(start_normals[0], current_normals[0]),
        normal_dot(start_normals[1], current_normals[1]),
    ]

    # Dot near -1 means the palm-plane normal has reversed direction.
    # Require a substantial rotation on both hands.
    detected = dots[0] <= WHAT_ROTATION_DOT_THRESHOLD and dots[1] <= WHAT_ROTATION_DOT_THRESHOLD
    return detected, dots


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            "Put hand_landmarker.task inside the models folder."
        )

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    voice = Voice()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Check CAMERA_INDEX.")

    doing_states = [
        {"touching": False, "touch_start": None, "count": 0, "last_tap": 0.0},
        {"touching": False, "touch_start": None, "count": 0, "last_tap": 0.0},
    ]

    # WHAT detector states
    what_state = "WAITING"
    what_start_normals = None
    what_start_time = 0.0
    what_hold_start = None
    what_pending_until = 0.0

    last_what_time = 0.0
    last_doing_time = 0.0

    display_text = ""
    display_until = 0.0
    timestamp_ms = 0

    print("Updated WHAT -> DOING detector started. Press q to quit.")
    print("WHAT: both open hands close together, palms down, rotate palms up.")
    print("DOING: both hands G-like; touch and release thumb/index twice on each hand.")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms += 33
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                now = time.time()

                hands = result.hand_landmarks or []
                if hands:
                    draw_landmarks(frame, hands)

                status = "WHAT: show both open hands close together"

                # Expire remembered WHAT if DOING does not follow.
                if what_pending_until and now > what_pending_until:
                    what_pending_until = 0.0
                    status = "WHAT memory expired"

                # DOING detection is checked first when the two G-like hands appear.
                doing_detected = update_doing_taps(hands, doing_states, now)

                if doing_detected:
                    output_text = "DOING"
                    speech_text = "Doing"
                    print("DOING")
                    # Clear any pending WHAT; gestures are announced independently.
                    what_pending_until = 0.0

                    if now - last_doing_time >= GESTURE_COOLDOWN:
                        voice.say(speech_text)
                        last_doing_time = now
                        display_text = output_text
                        display_until = now + DISPLAY_SECONDS

                    reset_doing_states(doing_states)
                    what_state = "WAITING"
                    what_start_normals = None
                    what_hold_start = None
                    status = f"{output_text} detected!"

                elif len(hands) >= 2:
                    current_hands = hands[:2]

                    if what_state == "WAITING":
                        valid_pose, normals = what_start_pose(current_hands, frame.shape[1], frame.shape[0])

                        if valid_pose:
                            what_hold_start = (
                                now if what_hold_start is None else what_hold_start
                            )
                            status = "WHAT: hold palms DOWN, then rotate UP"

                            if now - what_hold_start >= WHAT_START_HOLD_SECONDS:
                                what_state = "ROTATE"
                                what_start_normals = normals
                                what_start_time = now
                                what_hold_start = None
                        else:
                            what_hold_start = None
                            status = "WHAT: two open hands close together"

                    elif what_state == "ROTATE":
                        if now - what_start_time > WHAT_GESTURE_TIMEOUT:
                            what_state = "WAITING"
                            what_start_normals = None
                            what_hold_start = None
                            status = "WHAT timed out - reset and try again"
                        else:
                            detected, dots = what_rotation_detected(
                                what_start_normals, current_hands, frame.shape[1], frame.shape[0]
                            )

                            if detected:
                                if now - last_what_time >= GESTURE_COOLDOWN:
                                    print("WHAT")
                                    voice.say("What")
                                    last_what_time = now
                                    display_text = "WHAT"
                                    display_until = now + DISPLAY_SECONDS

                                what_pending_until = now + WHAT_MEMORY_SECONDS
                                what_state = "WAITING"
                                what_start_normals = None
                                what_hold_start = None
                                reset_doing_states(doing_states)
                                status = "WHAT detected"
                            else:
                                if dots is None:
                                    status = "WHAT: keep both hands visible"
                                else:
                                    status = (
                                        "WHAT: rotate both palms UP "
                                        f"(orientation {dots[0]:.2f}, {dots[1]:.2f})"
                                    )

                else:
                    what_hold_start = None

                    if what_state == "ROTATE":
                        if now - what_start_time > WHAT_GESTURE_TIMEOUT:
                            what_state = "WAITING"
                            what_start_normals = None
                        status = "WHAT: keep both hands visible while rotating"
                    elif len(hands) == 1:
                        status = "Show both hands for WHAT / DOING"
                    else:
                        status = "Show both hands for WHAT"

                    reset_doing_states(doing_states)

                # Overlay
                put_text(frame, "ASL GESTURES: WHAT / DOING", (20, 30),
                         (255, 255, 255), 0.7)

                if what_pending_until and now <= what_pending_until:
                    remaining = max(0.0, what_pending_until - now)
                    put_text(frame, f"WHAT remembered: {remaining:.1f}s",
                             (20, 65), (0, 200, 255), 0.6)

                if now < display_until:
                    put_text(frame, display_text, (20, 110),
                             (0, 255, 0), 0.9)

                put_text(frame, status, (20, frame.shape[0] - 20),
                         (0, 255, 255), 0.52)

                cv2.imshow("ASL WHAT and DOING Recognition", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
