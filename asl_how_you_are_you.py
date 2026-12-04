import cv2
import mediapipe as mp
import math
import os
import time
import queue
import threading

"""
ASL gesture prototype: HOW, YOU, and HOW -> YOU

Behavior:
- HOW gesture alone:
    Display HOW and speak "How".
    Remember HOW for 5 seconds.
- YOU gesture alone:
    Display YOU and speak "You".
- YOU performed within 5 seconds after HOW:
    Display ARE YOU and speak "Are you".
    (HOW was already displayed/spoken when it was detected.)

HOW is detected using the user's supplied two-hand curved-pose and
palm-orientation-change logic. YOU is detected as one index finger extended
with middle, ring and pinky folded.

This is a webcam-based approximation, not a certified ASL interpreter.
"""

MODEL_PATH = os.path.join("models", "hand_landmarker.task")
CAMERA_INDEX = 0

# HOW detector settings
START_HAND_DISTANCE = 0.32
START_HOLD_SECONDS = 0.25
ROTATION_CHANGE = 0.16
GESTURE_TIMEOUT = 2.5

# Sequence memory
HOW_MEMORY_SECONDS = 5.0

# YOU detector settings
YOU_HOLD_SECONDS = 0.20
YOU_INDEX_RATIO = 1.05
YOU_FOLDED_RATIO = 1.15

# Output and repeat control
GESTURE_COOLDOWN_SECONDS = 1.2
DISPLAY_SECONDS = 1.8


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def joint_angle(a, b, c):
    ab = (a.x - b.x, a.y - b.y)
    cb = (c.x - b.x, c.y - b.y)
    denom = math.hypot(*ab) * math.hypot(*cb)
    if denom < 1e-6:
        return 180.0
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / denom))))


def curved_hand(lm):
    # Approximate curled fingers: at least two PIP joints visibly bent.
    fingers = [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]
    bent = sum(
        joint_angle(lm[mcp], lm[pip], lm[tip]) < 165
        for tip, pip, mcp in fingers
    )
    return bent >= 2


def palm_orientation_score(lm):
    # Normal of the palm plane formed by wrist, index MCP and pinky MCP.
    a, b, c = lm[0], lm[5], lm[17]
    ab = (b.x-a.x, b.y-a.y, b.z-a.z)
    ac = (c.x-a.x, c.y-a.y, c.z-a.z)
    nx = ab[1]*ac[2] - ab[2]*ac[1]
    ny = ab[2]*ac[0] - ab[0]*ac[2]
    nz = ab[0]*ac[1] - ab[1]*ac[0]
    norm = math.sqrt(nx*nx + ny*ny + nz*nz)
    return abs(nz) / norm if norm > 1e-8 else 0.0


def is_you_gesture(hand):
    """Index pointing shape: index extended, other three fingers folded."""
    wrist = hand[0]

    index_extended = (
        dist(hand[8], wrist) > dist(hand[6], wrist) * YOU_INDEX_RATIO
    )
    middle_folded = (
        dist(hand[12], wrist) < dist(hand[10], wrist) * YOU_FOLDED_RATIO
    )
    ring_folded = (
        dist(hand[16], wrist) < dist(hand[14], wrist) * YOU_FOLDED_RATIO
    )
    pinky_folded = (
        dist(hand[20], wrist) < dist(hand[18], wrist) * YOU_FOLDED_RATIO
    )

    return (
        index_extended
        and middle_folded
        and ring_folded
        and pinky_folded
    )


def hand_center(lm):
    return (
        (lm[0].x + lm[5].x + lm[17].x) / 3,
        (lm[0].y + lm[5].y + lm[17].y) / 3,
    )


class Voice:
    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self.worker, daemon=True).start()

    def say(self, message):
        self.q.put(message)

    def worker(self):
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Volume = 100

            while True:
                message = self.q.get()
                if message is None:
                    break
                speaker.Speak(message)

            pythoncom.CoUninitialize()

        except Exception as exc:
            print("Voice unavailable:", exc)
            while True:
                message = self.q.get()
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


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Missing {MODEL_PATH}. Put hand_landmarker.task in the models folder."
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
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check CAMERA_INDEX.")

    # HOW detector state
    how_state = "WAITING"
    close_since = None
    start_scores = []
    how_gesture_start = 0.0

    # Sequence state
    how_pending_until = 0.0
    you_since = None

    # Prevent continuous recognition while holding a pose
    last_how_time = 0.0
    last_you_time = 0.0

    # On-screen output
    display_text = ""
    display_text_until = 0.0

    timestamp_ms = 0
    print("ASL HOW / YOU sequence detector started. Press q to quit.")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Could not read frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms += 33
                result = landmarker.detect_for_video(image, timestamp_ms)
                now = time.time()

                hands = result.hand_landmarks or []
                if hands:
                    draw_landmarks(frame, hands)

                status = "Show HOW with both hands"

                # Expire HOW memory if YOU does not follow within the window.
                if how_pending_until and now > how_pending_until:
                    how_pending_until = 0.0
                    you_since = None
                    status = "HOW memory expired"

                # -----------------------------------------------------
                # Detect HOW when two hands are visible.
                # -----------------------------------------------------
                if len(hands) >= 2:
                    h1, h2 = hands[0], hands[1]
                    c1, c2 = hand_center(h1), hand_center(h2)
                    gap = math.hypot(c1[0] - c2[0], c1[1] - c2[1])

                    both_curved = curved_hand(h1) and curved_hand(h2)
                    hands_close = gap <= START_HAND_DISTANCE
                    score = (
                        palm_orientation_score(h1)
                        + palm_orientation_score(h2)
                    ) / 2.0

                    height, width = frame.shape[:2]
                    cv2.line(
                        frame,
                        (int(c1[0] * width), int(c1[1] * height)),
                        (int(c2[0] * width), int(c2[1] * height)),
                        (255, 255, 0),
                        2,
                    )

                    if how_state == "WAITING":
                        if both_curved and hands_close:
                            close_since = now if close_since is None else close_since
                            status = "HOW: hold starting pose, then rotate"

                            if now - close_since >= START_HOLD_SECONDS:
                                how_state = "ROTATE"
                                how_gesture_start = now
                                start_scores = [score]
                        else:
                            close_since = None
                            status = "HOW: curve fingers and bring hands close"

                    elif how_state == "ROTATE":
                        if now - how_gesture_start > GESTURE_TIMEOUT:
                            how_state = "WAITING"
                            close_since = None
                            start_scores.clear()
                            status = "HOW timed out - try again"
                        else:
                            if len(start_scores) < 5:
                                start_scores.append(score)

                            baseline = sum(start_scores) / len(start_scores)

                            if score - baseline >= ROTATION_CHANGE:
                                # HOW is always displayed and spoken on its own.
                                if now - last_how_time >= GESTURE_COOLDOWN_SECONDS:
                                    print("HOW")
                                    voice.say("How")
                                    last_how_time = now
                                    display_text = "HOW"
                                    display_text_until = now + DISPLAY_SECONDS

                                # Remember HOW so the next YOU becomes ARE YOU.
                                how_pending_until = now + HOW_MEMORY_SECONDS
                                how_state = "WAITING"
                                close_since = None
                                start_scores.clear()
                                you_since = None
                                status = "HOW detected - now show YOU"
                            else:
                                status = "HOW: rotate both hands forward/outward"

                # -----------------------------------------------------
                # Detect YOU with one hand.
                # If HOW was detected recently, output ARE YOU instead.
                # -----------------------------------------------------
                elif len(hands) == 1:
                    hand = hands[0]

                    if is_you_gesture(hand):
                        you_since = now if you_since is None else you_since
                        status = "YOU shape detected - hold briefly"

                        if now - you_since >= YOU_HOLD_SECONDS:
                            if now - last_you_time >= GESTURE_COOLDOWN_SECONDS:
                                if how_pending_until and now <= how_pending_until:
                                    output_text = "ARE YOU"
                                    speech_text = "Are you"
                                    print("ARE YOU")
                                    how_pending_until = 0.0
                                else:
                                    output_text = "YOU"
                                    speech_text = "You"
                                    print("YOU")

                                voice.say(speech_text)
                                last_you_time = now
                                display_text = output_text
                                display_text_until = now + DISPLAY_SECONDS

                            you_since = None
                            status = "YOU detected"
                    else:
                        you_since = None
                        if how_pending_until and now <= how_pending_until:
                            status = "HOW remembered - point index finger for YOU"
                        else:
                            status = "YOU: extend index, fold other fingers"

                else:
                    you_since = None
                    if len(hands) == 0:
                        close_since = None
                        if how_state == "ROTATE" and now - how_gesture_start > GESTURE_TIMEOUT:
                            how_state = "WAITING"
                            start_scores.clear()

                        if how_pending_until and now <= how_pending_until:
                            status = "HOW remembered - show YOU"
                        else:
                            status = "Show both hands for HOW"
                    else:
                        status = "Use two hands for HOW, one hand for YOU"

                # -----------------------------------------------------
                # Overlay
                # -----------------------------------------------------
                put_text(frame, "ASL GESTURES: HOW / YOU", (20, 30),
                         (255, 255, 255), 0.7)

                if how_pending_until and now <= how_pending_until:
                    remaining = max(0.0, how_pending_until - now)
                    put_text(frame, f"HOW remembered: {remaining:.1f}s",
                             (20, 65), (0, 200, 255), 0.6)

                if now < display_text_until:
                    put_text(frame, display_text, (20, 110),
                             (0, 255, 0), 1.0)

                put_text(frame, status, (20, frame.shape[0] - 20),
                         (0, 255, 255), 0.55)

                cv2.imshow("ASL HOW and YOU Recognition", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
