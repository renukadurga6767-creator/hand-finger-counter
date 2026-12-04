"""Standalone custom I / WANT / TALK gesture detector with Windows voice.

Custom gesture definitions (not a validated ISL/ASL interpreter):
I: pinky extended, other three fingers folded.
WANT: two open hands move toward each other.
TALK: index and middle fingers extended; move one hand left-right.

Install: pip install opencv-python mediapipe pywin32
Model: models/hand_landmarker.task
Run: python i_want_talk_voice.py
Press Q to quit.
"""
import cv2, math, time, queue, threading
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = r"models\hand_landmarker.task"
CAMERA_INDEX = 0
VOICE = {"I": "I", "WANT": "I want", "TALK": "Talk"}
COOLDOWN = 1.5
DISPLAY_SECONDS = 1.5

speech_queue = queue.Queue()

def speech_worker():
    com = None
    try:
        import pythoncom
        import win32com.client
        com = pythoncom
        com.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate, voice.Volume = 0, 100
        while True:
            msg = speech_queue.get()
            try:
                if msg is None:
                    return
                print("Speaking:", msg)
                voice.Speak(msg)
            except Exception as exc:
                print("Speech error:", exc)
            finally:
                speech_queue.task_done()
    except Exception as exc:
        print("Windows voice initialization failed:", exc)
        print("Install pywin32 in the active environment.")
    finally:
        if com:
            try: com.CoUninitialize()
            except Exception: pass

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def dist(a, b):
    return math.hypot(a.x-b.x, a.y-b.y)

def extended(hand, tip, pip):
    return dist(hand[tip], hand[0]) > dist(hand[pip], hand[0]) * 1.08

def states(hand):
    return [extended(hand, t, p) for t, p in ((8,6),(12,10),(16,14),(20,18))]

def is_i(hand):
    s = states(hand)
    return s[3] and not any(s[:3])

def is_talk_shape(hand):
    """Index and middle extended; ring and pinky folded (permissive ratios)."""
    wrist = hand[0]
    index_ok = dist(hand[8], wrist) > dist(hand[6], wrist) * 1.03
    middle_ok = dist(hand[12], wrist) > dist(hand[10], wrist) * 1.03
    ring_folded = dist(hand[16], wrist) < dist(hand[14], wrist) * 1.18
    pinky_folded = dist(hand[20], wrist) < dist(hand[18], wrist) * 1.18
    return index_ok and middle_ok and ring_folded and pinky_folded

def is_open(hand):
    return all(states(hand))

def center(hand):
    ids = (0,5,9,13,17)
    return (sum(hand[i].x for i in ids)/5, sum(hand[i].y for i in ids)/5)

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
 (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
 (13,17),(17,18),(18,19),(19,20),(0,17)]

def draw_hand(frame, hand):
    h,w = frame.shape[:2]
    pts = [(int(p.x*w), int(p.y*h)) for p in hand]
    for a,b in CONNECTIONS: cv2.line(frame, pts[a], pts[b], (0,220,0), 2)
    for p in pts: cv2.circle(frame, p, 3, (0,0,255), -1)

class Detector:
    def __init__(self):
        self.last = {k:-COOLDOWN for k in VOICE}
        self.until = {k:0.0 for k in VOICE}
        self.want_history = deque()
        self.talk_history = deque()
        self.talk_direction = 0
        self.talk_extreme = None
        self.talk_reversals = 0

    def trigger(self, name, now):
        self.last[name] = now
        self.until[name] = now + DISPLAY_SECONDS
        print(name, "detected!")
        speech_queue.put(VOICE[name])

    def update_i(self, hand, now):
        if is_i(hand) and now-self.last["I"] >= COOLDOWN:
            self.trigger("I", now)
            return "I DETECTED!"
        return "I: SHOW PINKY ONLY"

    def update_want(self, hands, now):
        if len(hands) != 2 or not all(is_open(h) for h in hands):
            self.want_history.clear()
            return "WANT: SHOW TWO OPEN HANDS"
        a,b = center(hands[0]), center(hands[1])
        separation = math.hypot(a[0]-b[0], a[1]-b[1])
        self.want_history.append((now,separation))
        while self.want_history and now-self.want_history[0][0] > 1.2:
            self.want_history.popleft()
        if len(self.want_history) >= 8:
            start, current = self.want_history[0][1], self.want_history[-1][1]
            closing = (start-current)/max(start,1e-6)
            if start >= 0.18 and closing >= 0.22 and now-self.last["WANT"] >= COOLDOWN:
                self.want_history.clear()
                self.trigger("WANT", now)
                return "WANT DETECTED!"
            return f"WANT: HANDS CLOSING {max(0,closing)*100:.0f}%"
        return f"WANT: MOVE HANDS TOGETHER ({len(self.want_history)}/8)"

    def reset_talk_tracking(self):
        self.talk_history.clear()
        self.talk_direction = 0
        self.talk_extreme = None
        self.talk_reversals = 0

    def update_talk(self, hand, now):
        if not is_talk_shape(hand):
            self.reset_talk_tracking()
            return "TALK: SHOW INDEX + MIDDLE; FOLD OTHER TWO"

        x, _ = center(hand)
        self.talk_history.append((now, x))
        while self.talk_history and now - self.talk_history[0][0] > 3.0:
            self.talk_history.popleft()

        # Count direction reversals incrementally, frame by frame.
        swing = 0.025
        if self.talk_extreme is None:
            self.talk_extreme = x
        elif self.talk_direction == 0:
            delta = x - self.talk_extreme
            if abs(delta) >= swing:
                self.talk_direction = 1 if delta > 0 else -1
                self.talk_extreme = x
        elif self.talk_direction > 0:
            if x > self.talk_extreme:
                self.talk_extreme = x
            elif self.talk_extreme - x >= swing:
                self.talk_direction = -1
                self.talk_reversals += 1
                self.talk_extreme = x
        else:
            if x < self.talk_extreme:
                self.talk_extreme = x
            elif x - self.talk_extreme >= swing:
                self.talk_direction = 1
                self.talk_reversals += 1
                self.talk_extreme = x

        if self.talk_reversals >= 3 and now - self.last["TALK"] >= COOLDOWN:
            self.reset_talk_tracking()
            self.trigger("TALK", now)
            return "TALK DETECTED!"

        return f"TALK: MOVE LEFT-RIGHT | REVERSALS {self.talk_reversals}/3"

def main():
    base = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.HandLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.VIDEO,
        num_hands=2, min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5, min_tracking_confidence=0.45)
    landmarker = vision.HandLandmarker.create_from_options(opts)
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Could not open camera.")
        landmarker.close()
        speech_queue.put(None)
        return

    detector = Detector()
    start = time.monotonic()
    last_ms = 0
    print("I: pinky only | WANT: two open hands move together | TALK: two fingers + left-right")
    print("Press Q to quit.")
    try:
        cv2.namedWindow("I WANT TALK", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("I WANT TALK", 1100, 750)
        while True:
            ok, frame = camera.read()
            if not ok: break
            frame = cv2.flip(frame,1)
            now = time.monotonic()
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            ms = max(int((now-start)*1000),last_ms+1)
            last_ms = ms
            result = landmarker.detect_for_video(image,ms)
            hands = result.hand_landmarks or []
            for hand in hands: draw_hand(frame,hand)

            lines = [f"HANDS: {len(hands)}"]
            if len(hands) == 1:
                lines.append(detector.update_i(hands[0],now))
                lines.append(detector.update_talk(hands[0],now))
                detector.want_history.clear()
            elif len(hands) == 2:
                detector.talk_history.clear()
                lines.append(detector.update_want(hands,now))
            else:
                detector.want_history.clear()
                detector.talk_history.clear()
                lines.append("SHOW ONE OR TWO HANDS")

            cv2.putText(frame,"GESTURES: I | WANT | TALK",(20,35),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
            y = 75
            for line in lines:
                cv2.putText(frame,line,(20,y),cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,(0,255,0),2)
                y += 32
            active = [name for name,until in detector.until.items() if now < until]
            if active:
                cv2.putText(frame," + ".join(active)+"!",(20,frame.shape[0]-45),
                            cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,255,0),4)
            cv2.imshow("I WANT TALK",frame)
            if cv2.waitKey(1)&0xFF == ord("q"): break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        speech_queue.put(None)
        speech_thread.join(timeout=5)
        print("Application closed.")

if __name__ == "__main__":
    main()
