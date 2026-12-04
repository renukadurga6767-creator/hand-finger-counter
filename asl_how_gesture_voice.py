import cv2
import mediapipe as mp
import math
import os
import time
import queue
import threading

# ASL HOW gesture approximation:
# 1) Both hands make a curved/claw-like shape.
# 2) Bring the hands close together.
# 3) Rotate both hands forward/outward so the palm surfaces become visible.
# A front-facing webcam cannot reliably tell whether palms face physically UP;
# this detector uses a change in palm-plane orientation as an approximation.

MODEL_PATH = os.path.join("models", "hand_landmarker.task")
CAMERA_INDEX = 0
START_HAND_DISTANCE = 0.32
START_HOLD_SECONDS = 0.25
ROTATION_CHANGE = 0.16
GESTURE_TIMEOUT = 2.5
COOLDOWN_SECONDS = 2.0
DISPLAY_SECONDS = 1.5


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
    bent = sum(joint_angle(lm[mcp], lm[pip], lm[tip]) < 165
               for tip, pip, mcp in fingers)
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


def center(lm):
    return ((lm[0].x + lm[5].x + lm[17].x) / 3,
            (lm[0].y + lm[5].y + lm[17].y) / 3)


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

    state = "WAITING"
    close_since = None
    start_scores = []
    gesture_start = 0.0
    last_trigger = 0.0
    detected_until = 0.0
    timestamp_ms = 0

    print("ASL HOW detector running. Press q to quit.")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms += 33
                result = landmarker.detect_for_video(image, timestamp_ms)
                now = time.time()
                status = "Show both hands"

                if result.hand_landmarks and len(result.hand_landmarks) >= 2:
                    hands = result.hand_landmarks[:2]
                    h1, h2 = hands
                    c1, c2 = center(h1), center(h2)
                    gap = math.hypot(c1[0]-c2[0], c1[1]-c2[1])
                    is_curved = curved_hand(h1) and curved_hand(h2)
                    close = gap <= START_HAND_DISTANCE
                    score = (palm_orientation_score(h1) +
                             palm_orientation_score(h2)) / 2

                    for hand in hands:
                        for point in hand:
                            cv2.circle(frame,
                                       (int(point.x*frame.shape[1]),
                                        int(point.y*frame.shape[0])),
                                       3, (255, 180, 0), -1)
                    cv2.line(frame,
                             (int(c1[0]*frame.shape[1]), int(c1[1]*frame.shape[0])),
                             (int(c2[0]*frame.shape[1]), int(c2[1]*frame.shape[0])),
                             (255, 255, 0), 2)

                    if state == "WAITING":
                        if is_curved and close:
                            close_since = now if close_since is None else close_since
                            status = "Starting pose: hold, then rotate hands"
                            if now - close_since >= START_HOLD_SECONDS:
                                state = "ROTATE"
                                gesture_start = now
                                start_scores = [score]
                        else:
                            close_since = None
                            status = "Curve fingers and bring hands close"

                    elif state == "ROTATE":
                        if now - gesture_start > GESTURE_TIMEOUT:
                            state = "WAITING"
                            close_since = None
                            start_scores.clear()
                            status = "Timed out - try again"
                        else:
                            if len(start_scores) < 5:
                                start_scores.append(score)
                            baseline = sum(start_scores) / len(start_scores)
                            if score - baseline >= ROTATION_CHANGE:
                                if now - last_trigger >= COOLDOWN_SECONDS:
                                    print("HOW!")
                                    voice.say("How")
                                    last_trigger = now
                                    detected_until = now + DISPLAY_SECONDS
                                state = "WAITING"
                                close_since = None
                                start_scores.clear()
                                status = "HOW detected!"
                            else:
                                status = "Rotate both hands forward/outward"
                else:
                    close_since = None
                    if state == "ROTATE" and now - gesture_start > GESTURE_TIMEOUT:
                        state = "WAITING"
                        start_scores.clear()
                    status = "Keep both hands visible"

                if now < detected_until:
                    cv2.putText(frame, "HOW!", (20, 65),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
                cv2.putText(frame, "ASL HOW", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, status, (20, frame.shape[0]-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.imshow("ASL HOW Gesture Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
