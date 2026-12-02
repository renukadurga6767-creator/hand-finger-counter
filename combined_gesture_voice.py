import cv2
import mediapipe as mp
import math
import time
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import pyttsx3
import threading
import queue

# ===================== voice msg CONFIG =====================
GESTURE_MESSAGES = {
    "HELLO": "Hello! Nice to meet you.",
    "GOODBYE": "Goodbye! I will see you later.",
    "GO": "Go! It's time to leave.",
    "COME": "Come here!",
    "REPEAT": "Let's do it again!"
}

speech_queue = queue.Queue(maxsize=8)


def speech_worker():
    """Use Windows SAPI directly on one COM-initialized worker thread."""
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    voice = None
    try:
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = 0  # Normal speaking rate
        voice.Volume = 100

        while True:
            message = speech_queue.get()
            try:
                if message is None:
                    break
                # Synchronous Speak completes before the next queued message.
                voice.Speak(message)
            except Exception as exc:
                print(f"Voice playback error: {exc}")
            finally:
                speech_queue.task_done()
    except Exception as exc:
        print(f"Could not initialize Windows voice: {exc}")
    finally:
        voice = None
        pythoncom.CoUninitialize()


# Start speech in a separate thread so speech never blocks camera processing.
speech_thread = threading.Thread(target=speech_worker, name="GestureSpeech", daemon=True)
speech_thread.start()


def speak_gesture(gesture):
    """Queue one sentence when a gesture detector reports a new recognition."""
    message = GESTURE_MESSAGES.get(gesture)
    if message:
        try:
            speech_queue.put_nowait(message)
            print(f"Voice queued: {gesture} -> {message}")
        except queue.Full:
            print("Voice queue is full; skipped:", gesture)

# ===================== CONFIG =====================
MODEL_PATH = r"models\hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 2
DEBUG = True

# COME / GO settings (preserved from the supplied curve-based scripts)
START_HOLD = 0.18
END_HOLD = 0.15
GESTURE_TIMEOUT = 4.0
START_TOL = 65
END_TOL = 70
MIN_ROTATION = 65
MIN_PATH_PX = 45
MIN_CURVE_RATIO = 1.08
DYNAMIC_DISPLAY_SECONDS = 2.0

# HELLO / GOODBYE settings (from supplied working script)
WAVE_HISTORY_SECONDS = 2.0
WAVE_DIRECTION_CHANGE_THRESHOLD = 0.045
WAVE_MIN_DIRECTION_CHANGES = 3
WAVE_COOLDOWN_SECONDS = 2.0
HELLO_DISPLAY_SECONDS = 1.5
FACE_SIDE_MARGIN = 0.10
FACE_SIDE_MAX_DISTANCE = 0.85
MIN_FINGERS_EXTENDED = 3
MIN_FINGERS_FOLDED = 3
STATE_STABLE_SECONDS = 0.12
GESTURE_TIMEOUT_SECONDS = 5.5
COOLDOWN_SECONDS = 1.5
GOODBYE_DISPLAY_SECONDS = 2.5
FACE_POSITION_GRACE_SECONDS = 0.75
HAND_LOST_GRACE_SECONDS = 0.60
REQUIRED_FOLD_CYCLES = 2

# REPEAT circular-motion settings (from the separately tested detector).
REPEAT_HISTORY_SECONDS = 4.0
REPEAT_MIN_SAMPLES = 12
REPEAT_MIN_RADIUS = 0.018
REPEAT_MIN_ROTATION_DEG = 255
REPEAT_MIN_DIRECTION_CONSISTENCY = 0.65
REPEAT_MIN_PATH_LENGTH = 0.10
REPEAT_MAX_RADIUS_VARIATION = 0.65
REPEAT_COOLDOWN_SECONDS = 1.5
REPEAT_DISPLAY_SECONDS = 1.5

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# ===================== SHARED HELPERS =====================
def angle_deg(dx, dy):
    return math.degrees(math.atan2(dy, dx))

def angle_diff(a, b):
    return (b - a + 180) % 360 - 180

def xy(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

def index_angle(hand, w, h):
    base = xy(hand[5], w, h)
    tip = xy(hand[8], w, h)
    return angle_deg(tip[0] - base[0], tip[1] - base[1]), tip

def index_only_pose(hand):
    wrist = hand[0]
    def d(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)
    index_extended = d(hand[8], wrist) > d(hand[6], wrist) * 1.08
    other_curled = all(d(hand[tip], wrist) < d(hand[pip], wrist) * 1.12
                       for tip, pip in ((12,10),(16,14),(20,18)))
    return index_extended and other_curled

def repeat_index_only_pose(hand):
    """REPEAT pose: index extended; middle, ring and little fingers folded."""
    wrist = hand[0]
    def d(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)
    index_extended = d(hand[8], wrist) > d(hand[6], wrist) * 1.03
    other_fingers_folded = all(
        d(hand[tip], wrist) < d(hand[pip], wrist) * 1.18
        for tip, pip in ((12, 10), (16, 14), (20, 18))
    )
    return index_extended and other_fingers_folded


def sort_hands(hands, w, h):
    data = []
    for hand in hands:
        wrist_x = xy(hand[0], w, h)[0]
        ang, tip = index_angle(hand, w, h)
        data.append((wrist_x, hand, ang, tip))
    data.sort(key=lambda x: x[0])
    return data[0], data[1]

def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0,255,0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0,0,255), -1)
    return points

def get_finger_states(landmarks):
    tips = [8,12,16,20]
    pips = [6,10,14,18]
    return [landmarks[tip].y < landmarks[pip].y for tip,pip in zip(tips,pips)]

def is_thumb_extended(landmarks):
    thumb_tip, thumb_joint, index_base = landmarks[4], landmarks[3], landmarks[5]
    return abs(thumb_tip.x-index_base.x) > abs(thumb_joint.x-index_base.x)

def is_open_hand_for_hello(landmarks):
    return all(get_finger_states(landmarks)) and is_thumb_extended(landmarks)

def get_hand_center(landmarks):
    ids = [0,5,9,13,17]
    return (sum(landmarks[i].x for i in ids)/len(ids),
            sum(landmarks[i].y for i in ids)/len(ids))

def get_extended_count(landmarks):
    return sum(get_finger_states(landmarks))

def get_folded_count(landmarks):
    return 4 - get_extended_count(landmarks)

def get_hand_state(landmarks):
    extended = get_extended_count(landmarks)
    folded = 4 - extended
    if extended >= MIN_FINGERS_EXTENDED:
        return "OPEN"
    if folded >= MIN_FINGERS_FOLDED:
        return "FOLDED"
    return "TRANSITION"

def hand_near_side_of_face(center, face_box, frame_width, frame_height):
    if face_box is None:
        return False
    fx, fy, fw, fh = face_box
    hx, hy = center
    hand_px, hand_py = hx*frame_width, hy*frame_height
    vertical_ok = fy-0.10*fh <= hand_py <= fy+0.95*fh
    left_gap = (fx-hand_px)/fw
    right_gap = (hand_px-(fx+fw))/fw
    beside_left = FACE_SIDE_MARGIN <= left_gap <= FACE_SIDE_MAX_DISTANCE
    beside_right = FACE_SIDE_MARGIN <= right_gap <= FACE_SIDE_MAX_DISTANCE
    return vertical_ok and (beside_left or beside_right)


# ===================== COME / GO STATEFUL DETECTOR =====================
class CurveGestureDetector:
    def __init__(self, name, start_inward, end_inward):
        self.name = name
        self.start_inward = start_inward
        self.end_inward = end_inward
        self.reset()

    def reset(self):
        self.state = "WAIT_START"
        self.start_since = None
        self.end_since = None
        self.move_started = None
        self.prev_angles = None
        self.rotations = [0.0, 0.0]
        self.paths = [deque(maxlen=120), deque(maxlen=120)]
        self.path_lengths = [0.0, 0.0]
        self.message = f"Start pose for {self.name}"
        self.done_until = 0.0

    def start_pose(self, a_left, a_right):
        # Mirrored-view inward: left finger ~0 degrees, right ~180 degrees.
        # Outward: left ~180, right ~0.
        if self.start_inward:
            return abs(angle_diff(a_left, 0)) <= START_TOL and abs(angle_diff(a_right, 180)) <= START_TOL
        return abs(angle_diff(a_left, 180)) <= START_TOL and abs(angle_diff(a_right, 0)) <= START_TOL


    def end_pose(self, a_left, a_right):
        if self.end_inward:
            return abs(angle_diff(a_left, 0)) <= END_TOL and abs(angle_diff(a_right, 180)) <= END_TOL
        return abs(angle_diff(a_left, 180)) <= END_TOL and abs(angle_diff(a_right, 0)) <= END_TOL


    def update(self, left_angle, right_angle, left_tip, right_tip, pose_ok, now):
        detected = False
        curve_ratios = [1.0, 1.0]
        angles = [left_angle, right_angle]
        tips = [left_tip, right_tip]
        if self.state == "WAIT_START":
            if pose_ok and self.start_pose(left_angle, right_angle):
                if self.start_since is None:
                    self.start_since = now
                elif now-self.start_since >= START_HOLD:
                    self.state = "TRACK_CURVE"
                    self.move_started = now
                    self.prev_angles = angles[:]
                    self.rotations = [0.0,0.0]
                    self.paths = [deque([left_tip], maxlen=120), deque([right_tip], maxlen=120)]
                    self.path_lengths = [0.0,0.0]
                    self.start_since = None
                    self.message = f"Draw curves for {self.name}"
            else:
                self.start_since = None
        elif self.state == "TRACK_CURVE":
            if not pose_ok:
                self.state = "WAIT_START"
                self.prev_angles = None
                self.paths = [deque(maxlen=120),deque(maxlen=120)]
                self.message = "Index-only pose lost - reset"
            elif now-self.move_started > GESTURE_TIMEOUT:
                self.state = "WAIT_START"
                self.prev_angles = None
                self.message = "Timed out - try again"
            else:
                for i in range(2):
                    self.rotations[i] += angle_diff(self.prev_angles[i], angles[i])
                self.prev_angles = angles[:]
                for i, tip in enumerate(tips):
                    if self.paths[i]:
                        old = self.paths[i][-1]
                        self.path_lengths[i] += math.hypot(tip[0]-old[0], tip[1]-old[1])
                    self.paths[i].append(tip)
                for i in range(2):
                    if len(self.paths[i]) >= 3:
                        startp, endp = self.paths[i][0], self.paths[i][-1]
                        chord = max(1.0, math.hypot(endp[0]-startp[0], endp[1]-startp[1]))
                        curve_ratios.append(self.path_lengths[i]/chord)
                    else:
                        curve_ratios.append(1.0)
                # Normalize array lengths (initial defaults are only display-safe).
                curve_ratios = curve_ratios[-2:]
                rotation_ok = abs(self.rotations[0]) >= MIN_ROTATION and abs(self.rotations[1]) >= MIN_ROTATION
                movement_ok = self.path_lengths[0] >= MIN_PATH_PX and self.path_lengths[1] >= MIN_PATH_PX
                curve_ok = curve_ratios[0] >= MIN_CURVE_RATIO and curve_ratios[1] >= MIN_CURVE_RATIO
                motion_ok = rotation_ok or curve_ok
                if self.end_pose(left_angle, right_angle) and movement_ok and motion_ok:
                    if self.end_since is None:
                        self.end_since = now
                    elif now-self.end_since >= END_HOLD:
                        self.state = "DONE"
                        self.message = f"{self.name}!"
                        self.done_until = now+DYNAMIC_DISPLAY_SECONDS
                        self.end_since = None
                        detected = True
                else:
                    self.end_since = None
        elif self.state == "DONE":
            if now >= self.done_until:
                self.state = "WAIT_START"
                self.start_since = None
                self.end_since = None
                self.prev_angles = None
                self.paths = [deque(maxlen=120),deque(maxlen=120)]
                self.message = f"Start pose for {self.name}"
        return detected, curve_ratios


# COME source: outward start -> inward finish. GO source: inward start -> outward finish.
come_detector = CurveGestureDetector("COME", start_inward=False, end_inward=True)
go_detector = CurveGestureDetector("GO", start_inward=True, end_inward=False)

# ===================== HELLO WAVE DETECTOR =====================
def detect_wave(hand_landmarks, history, last_hello_time, now):
    if not is_open_hand_for_hello(hand_landmarks):
        history.clear()
        return False, "OPEN HAND TEST FAILED", 0, 0.0
    center_x, _ = get_hand_center(hand_landmarks)
    history.append((now, center_x))
    while history and now-history[0][0] > WAVE_HISTORY_SECONDS:
        history.popleft()
    if now-last_hello_time < WAVE_COOLDOWN_SECONDS:
        return False, "COOLDOWN", 0, 0.0
    threshold = WAVE_DIRECTION_CHANGE_THRESHOLD
    direction_changes = 0
    direction = 0
    anchor_x = history[0][1] if history else center_x
    last_extreme_x = anchor_x
    movement = center_x-anchor_x
    for _, x in list(history)[1:]:
        if direction == 0:
            dx = x-anchor_x
            if abs(dx) >= threshold:
                direction = 1 if dx > 0 else -1
                last_extreme_x = x
                anchor_x = x
        elif direction == 1:
            if x > last_extreme_x:
                last_extreme_x = x
            elif last_extreme_x-x >= threshold:
                direction = -1
                direction_changes += 1
                anchor_x = x
                last_extreme_x = x
        else:
            if x < last_extreme_x:
                last_extreme_x = x
            elif x-last_extreme_x >= threshold:
                direction = 1
                direction_changes += 1
                anchor_x = x
                last_extreme_x = x
    if history:
        movement = center_x-history[0][1]
    if direction_changes >= WAVE_MIN_DIRECTION_CHANGES:
        history.clear()
        return True, "WAVE DETECTED", direction_changes, movement
    return False, "WAVE HAND LEFT-RIGHT", direction_changes, movement


# ===================== GOODBYE DETECTOR =====================
class GoodbyeDetector:
    def __init__(self):
        self.sequence_started = False
        self.fold_cycles = 0
        self.waiting_for = "OPEN"
        self.sequence_start_time = 0.0
        self.last_trigger_time = -COOLDOWN_SECONDS
        self.state_candidate = None
        self.state_candidate_start = 0.0
        self.stable_state = "UNKNOWN"
        self.invalid_since = None

    def reset_sequence(self):
        self.sequence_started = False
        self.fold_cycles = 0
        self.waiting_for = "OPEN"
        self.sequence_start_time = 0.0
        self.state_candidate = None
        self.state_candidate_start = 0.0
        self.stable_state = "UNKNOWN"
        self.invalid_since = None

    def update_stable_state(self, current_state, now):
        if current_state not in ("OPEN", "FOLDED"):
            return self.stable_state
        if current_state != self.state_candidate:
            self.state_candidate = current_state
            self.state_candidate_start = now
            return self.stable_state
        if now-self.state_candidate_start >= STATE_STABLE_SECONDS:
            self.stable_state = current_state
        return self.stable_state


    def update(self, current_state, beside_face, now, hand_present=True):
        valid_position = hand_present and (beside_face or self.sequence_started)
        if not valid_position:
            if self.invalid_since is None:
                self.invalid_since = now
            grace = HAND_LOST_GRACE_SECONDS if not hand_present else FACE_POSITION_GRACE_SECONDS
            if now-self.invalid_since > grace:
                self.reset_sequence()
            if self.sequence_started:
                return False, "TRACKING INTERRUPTION - CONTINUE", self.fold_cycles
            return False, "PLACE HAND BESIDE FACE", self.fold_cycles
        self.invalid_since = None
        stable_state = self.update_stable_state(current_state, now)
        if now-self.last_trigger_time < COOLDOWN_SECONDS:
            remaining = COOLDOWN_SECONDS-(now-self.last_trigger_time)
            return False, f"COOLDOWN {remaining:.1f}s", self.fold_cycles
        if self.sequence_started and now-self.sequence_start_time > GESTURE_TIMEOUT_SECONDS:
            self.reset_sequence()
            return False, "TIMEOUT - START OPEN HAND", 0
        if not self.sequence_started:
            if stable_state == "OPEN" and beside_face and hand_present:
                self.sequence_started = True
                self.sequence_start_time = now
                self.fold_cycles = 0
                self.waiting_for = "FOLDED"
                return False, "STARTED - FOLD FINGERS", self.fold_cycles
            return False, "SHOW OPEN HAND BESIDE FACE", self.fold_cycles
        if self.waiting_for == "FOLDED":
            if stable_state == "FOLDED":
                self.fold_cycles += 1
                self.waiting_for = "OPEN"
                return False, f"FOLD {self.fold_cycles}/{REQUIRED_FOLD_CYCLES} - OPEN", self.fold_cycles
            return False, "FOLD FINGERS", self.fold_cycles
        if self.waiting_for == "OPEN":
            if stable_state == "OPEN":
                if self.fold_cycles >= REQUIRED_FOLD_CYCLES:
                    self.last_trigger_time = now
                    self.reset_sequence()
                    return True, "GOODBYE DETECTED!", REQUIRED_FOLD_CYCLES
                self.waiting_for = "FOLDED"
                return False, "OPEN - FOLD AGAIN", self.fold_cycles
            return False, "OPEN FINGERS", self.fold_cycles
        return False, "READY", self.fold_cycles


# ===================== REPEAT CIRCULAR-MOTION DETECTOR =====================
class RepeatGestureDetector:
    def __init__(self):
        self.points = deque()
        self.last_trigger_time = -REPEAT_COOLDOWN_SECONDS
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
        """Return True only when a new complete circular REPEAT gesture is recognized."""
        if not repeat_index_only_pose(hand):
            self.reset_tracking()
            self.status = "SHOW INDEX-ONLY POSE"
            return False

        tip = hand[8]
        self.points.append((now, float(tip.x), float(tip.y)))

        while self.points and now - self.points[0][0] > REPEAT_HISTORY_SECONDS:
            self.points.popleft()

        if now - self.last_trigger_time < REPEAT_COOLDOWN_SECONDS:
            remaining = REPEAT_COOLDOWN_SECONDS - (now - self.last_trigger_time)
            self.status = f"COOLDOWN {remaining:.1f}s"
            return False

        if len(self.points) < REPEAT_MIN_SAMPLES:
            self.status = f"DRAW ONE CIRCLE ({len(self.points)}/{REPEAT_MIN_SAMPLES})"
            return False

        xs = [p[1] for p in self.points]
        ys = [p[2] for p in self.points]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)

        radii = [
            math.hypot(x - center_x, y - center_y)
            for x, y in zip(xs, ys)
        ]
        mean_radius = sum(radii) / len(radii)

        if mean_radius < REPEAT_MIN_RADIUS:
            self.status = "MAKE A LARGER CIRCLE"
            return False

        radius_std = math.sqrt(
            sum((r - mean_radius) ** 2 for r in radii) / len(radii)
        )
        radius_variation = radius_std / mean_radius

        angles = [
            math.atan2(y - center_y, x - center_x)
            for x, y in zip(xs, ys)
        ]

        signed_rotation = 0.0
        total_angular_motion = 0.0
        for previous, current in zip(angles, angles[1:]):
            delta = (current - previous + math.pi) % (2 * math.pi) - math.pi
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

        circle_shape_ok = radius_variation <= REPEAT_MAX_RADIUS_VARIATION
        rotation_ok = rotation_deg >= REPEAT_MIN_ROTATION_DEG
        direction_ok = direction_consistency >= REPEAT_MIN_DIRECTION_CONSISTENCY
        movement_ok = path_length >= REPEAT_MIN_PATH_LENGTH

        if circle_shape_ok and rotation_ok and direction_ok and movement_ok:
            self.last_trigger_time = now
            self.detected_until = now + REPEAT_DISPLAY_SECONDS
            self.status = "REPEAT DETECTED!"
            self.reset_tracking()
            return True

        self.status = (
            f"ROT: {rotation_deg:.0f}/{REPEAT_MIN_ROTATION_DEG} deg | "
            f"CIRCLE: {'OK' if circle_shape_ok else 'KEEP CIRCULAR'}"
        )
        return False


# ===================== MAIN APPLICATION =====================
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
        print("Error: Could not open camera")
        landmarker.close()
        try:
            speech_queue.put(None, timeout=1.0)
            speech_thread.join(timeout=3.0)
        except queue.Full:
            pass
        return

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    goodbye_detector = GoodbyeDetector()
    repeat_detector = RepeatGestureDetector()
    start_time = time.monotonic()
    wave_history = deque()
    last_hello_time = -WAVE_COOLDOWN_SECONDS
    hello_display_until = 0.0
    goodbye_display_until = 0.0
    come_display_until = 0.0
    go_display_until = 0.0
    repeat_display_until = 0.0
    hello_direction_changes = 0
    hello_movement = 0.0
    hello_status = "SHOW HAND"
    goodbye_status = "NO HAND"
    repeat_status = "NO HAND"
    come_curve_ratio = [1.0, 1.0]
    go_curve_ratio = [1.0, 1.0]
    last_timestamp_ms = 0

    print("="*60)
    print("COMBINED HAND GESTURE RECOGNITION")
    print("COME: two index fingers outward -> curve inward")
    print("GO: two index fingers inward -> curve outward")
    print("HELLO: open palm wave left-right")
    print("GOODBYE: hand beside face, fold/open twice")
    print("REPEAT: show one index finger and draw one complete circle")
    print("Press Q to quit")
    print("="*60)

    try:
        cv2.namedWindow("AI Hand Gestures", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AI Hand Gestures", 1280, 720)
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame")
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()

            # Face detection retained for GOODBYE.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
            face_box = max(faces, key=lambda r:r[2]*r[3]) if len(faces) else None
            face_detected = face_box is not None
            if face_box is not None:
                fx, fy, fw, fh = face_box
                cv2.rectangle(frame, (fx,fy), (fx+fw,fy+fh), (255,180,0), 2)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((now-start_time)*1000)
            timestamp_ms = max(timestamp_ms, last_timestamp_ms+1)
            last_timestamp_ms = timestamp_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            hands = result.hand_landmarks or []

            come_trigger = go_trigger = hello_trigger = goodbye_trigger = repeat_trigger = False
            pose_ok = False
            come_state = come_detector.state
            go_state = go_detector.state
            come_curve_ratio = [1.0,1.0]
            go_curve_ratio = [1.0,1.0]
            hand_detected = bool(hands)
            extended_count = folded_count = 0
            hand_state = "NO HAND"
            beside_face = False
            hello_status = "NO HAND"
            goodbye_status = "NO HAND"
            repeat_status = "NO HAND"

            # Two-hand dynamic gestures. Left/right order is based on screen x.
            if len(hands) >= 2:
                repeat_detector.reset_tracking()
                repeat_detector.status = "USE ONE HAND FOR REPEAT"
                left, right = sort_hands(hands[:2], width, height)
                la, lt = left[2], left[3]
                ra, rt = right[2], right[3]
                pose_ok = index_only_pose(left[1]) and index_only_pose(right[1])
                for idx, hand in enumerate((left[1], right[1])):
                    base, tip = xy(hand[5],width,height), xy(hand[8],width,height)
                    cv2.line(frame,base,tip,(0,255,255),3)
                    cv2.circle(frame,tip,8,(0,255,0),-1)
                come_trigger, come_curve_ratio = come_detector.update(la,ra,lt,rt,pose_ok,now)
                go_trigger, go_curve_ratio = go_detector.update(la,ra,lt,rt,pose_ok,now)
                come_state = come_detector.state
                go_state = go_detector.state
                if come_trigger:
                    print("COME!")
                    speak_gesture("COME")
                    come_display_until = now+DYNAMIC_DISPLAY_SECONDS
                    wave_history.clear()
                if go_trigger:
                    print("GO!")
                    speak_gesture("GO")
                    go_display_until = now+DYNAMIC_DISPLAY_SECONDS
                    wave_history.clear()
                # Curve traces for both dynamic gestures (detector tracks internally).
                for detector in (come_detector, go_detector):
                    for idx, path in enumerate(detector.paths):
                        for j in range(1,len(path)):
                            cv2.line(frame,path[j-1],path[j],(255,100,0),2)

            # Single-hand HELLO/GOODBYE use the first detected hand if present.
            if hands:
                hand = hands[0]
                # REPEAT is intentionally evaluated only with exactly one hand.
                if len(hands) == 1:
                    repeat_trigger = repeat_detector.update(hand, now)
                    repeat_status = repeat_detector.status
                    if repeat_trigger:
                        print("REPEAT!")
                        speak_gesture("REPEAT")
                        repeat_display_until = now + REPEAT_DISPLAY_SECONDS
                        wave_history.clear()
                else:
                    repeat_detector.reset_tracking()
                    repeat_detector.status = "USE ONE HAND FOR REPEAT"
                    repeat_status = repeat_detector.status

                draw_hand(frame, hand)
                center = get_hand_center(hand)
                extended_count = get_extended_count(hand)
                folded_count = get_folded_count(hand)
                hand_state = get_hand_state(hand)
                beside_face = hand_near_side_of_face(center,face_box,width,height)
                cx,cy = int(center[0]*width),int(center[1]*height)
                cv2.circle(frame,(cx,cy),8,(255,0,255),-1)
                # GOODBYE is evaluated first and suppresses wave while its sequence is active.
                goodbye_trigger, goodbye_status, fold_cycles = goodbye_detector.update(
                    hand_state, beside_face, now, hand_present=True)
                if goodbye_trigger:
                    print("GOODBYE!")
                    speak_gesture("GOODBYE")
                    goodbye_display_until = now+GOODBYE_DISPLAY_SECONDS
                    wave_history.clear()
                if not goodbye_detector.sequence_started and not goodbye_trigger:
                    if is_open_hand_for_hello(hand):
                        hello_trigger, hello_status, hello_direction_changes, hello_movement = detect_wave(
                            hand,wave_history,last_hello_time,now)
                        if hello_trigger:
                            print("HELLO!")
                            speak_gesture("HELLO")
                            last_hello_time = now
                            hello_display_until = 0.0
                            hello_display_until = now+HELLO_DISPLAY_SECONDS
                    else:
                        wave_history.clear()
                        hello_status = "OPEN HAND TEST FAILED"
                else:
                    wave_history.clear()
                    hello_status = "GOODBYE SEQUENCE ACTIVE"
            else:
                repeat_detector.reset_tracking()
                repeat_detector.status = "NO HAND"
                repeat_status = repeat_detector.status
                wave_history.clear()
                goodbye_trigger, goodbye_status, fold_cycles = goodbye_detector.update(
                    "UNKNOWN",False,now,hand_present=False)

            # Result overlay: show most recent active label with clear priority.
            if now < repeat_display_until:
                active_gesture = "REPEAT"
            elif now < hello_display_until:
                active_gesture = "HELLO"
            elif now < goodbye_display_until:
                active_gesture = "GOODBYE"
            elif now < come_display_until:
                active_gesture = "COME"
            elif now < go_display_until:
                active_gesture = "GO"
            else:
                active_gesture = "NONE"
            cv2.putText(frame,f"GESTURE: {active_gesture}",(25,45),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,255),3)
            cv2.putText(frame,"COME: outward -> curve inward | GO: inward -> curve outward",(25,85),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)
            cv2.putText(frame,"HELLO: wave open palm | GOODBYE: fold fingers by face",(25,115),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)

            if DEBUG:
                debug_lines = [
                    (f"HANDS: {len(hands)} | FACE: {'YES' if face_detected else 'NO'}",(25,150)),
                    (f"HAND STATE: {hand_state} | EXT/FOLD: {extended_count}/{folded_count}",(25,180)),
                    (f"GOODBYE: {goodbye_status}",(25,210)),
                    (f"REPEAT: {repeat_status} | ROT: {repeat_detector.last_rotation:.0f} deg | DIR: {repeat_detector.last_consistency:.2f}",(25,360)),
                    (f"HELLO: {hello_status} | WAVE CHANGES: {hello_direction_changes}",(25,240)),
                    (f"COME STATE: {come_state} | ROT: {come_detector.rotations[0]:.0f}/{come_detector.rotations[1]:.0f} | PATH: {come_detector.path_lengths[0]:.0f}/{come_detector.path_lengths[1]:.0f}",(25,270)),
                    (f"GO STATE: {go_state} | ROT: {go_detector.rotations[0]:.0f}/{go_detector.rotations[1]:.0f} | PATH: {go_detector.path_lengths[0]:.0f}/{go_detector.path_lengths[1]:.0f}",(25,300)),
                    (f"COME CURVE: {come_curve_ratio[0]:.2f}/{come_curve_ratio[1]:.2f} | GO CURVE: {go_curve_ratio[0]:.2f}/{go_curve_ratio[1]:.2f}",(25,330)),
                ]
                for text,position in debug_lines:
                    cv2.putText(frame,text,position,cv2.FONT_HERSHEY_SIMPLEX,0.52,(255,255,0),2)
            if now < goodbye_display_until:
                cv2.putText(frame,"GOODBYE!",(25,height-55),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),4)
            if now < hello_display_until:
                cv2.putText(frame,"HELLO!",(25,height-105),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)
            if now < come_display_until:
                cv2.putText(frame,"COME!",(25,height-155),cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,255,0),4)
            if now < go_display_until:
                cv2.putText(frame,"GO!",(25,height-205),cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,0,255),4)
            if now < repeat_display_until:
                cv2.putText(frame,"REPEAT!",(25,height-255),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)

            cv2.imshow("AI Hand Gestures", frame)
            if cv2.waitKey(1)&0xFF == ord('q'):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        # Ask the speech thread to finish any queued sentence and then exit.
        try:
            speech_queue.put(None, timeout=1.0)
            speech_thread.join(timeout=8.0)
        except queue.Full:
            print("Could not stop the voice worker cleanly.")
        print("Combined gesture application closed.")

if __name__ == "__main__":
    main()
