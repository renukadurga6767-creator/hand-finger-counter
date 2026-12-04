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
    "GO": "Go! its time to leave.",
    "COME": "Come here!",
    "REPEAT": "Let's do it again!",
    "I": "I",
    "WANT": "want",
    "TALK": "Talk",
    "TO": "to",
    "HOW": "How",
    "YOU": "You",
    "ARE YOU": "Are you"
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

# I / WANT / TALK settings copied from the separately tested standalone app.
I_WANT_TALK_COOLDOWN = 1.5
I_WANT_TALK_DISPLAY_SECONDS = 1.5
WANT_HISTORY_SECONDS = 1.2
WANT_MIN_SAMPLES = 8
WANT_MIN_START_SEPARATION = 0.18
WANT_MIN_CLOSING_RATIO = 0.22
TALK_HISTORY_SECONDS = 3.0
TALK_SWING = 0.025
TALK_REQUIRED_REVERSALS = 3

# TO: vertical dominant index + horizontal non-dominant index moving to touch.
TO_NEAR_TOUCH_DISTANCE = 0.055
TO_HOLD_NEAR_SECONDS = 0.20
TO_MIN_APPROACH_CHANGE = 0.008
TO_COOLDOWN_SECONDS = 2.0
TO_DISPLAY_SECONDS = 1.5

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# HOW / YOU settings integrated from the separately working standalone app.
HOW_START_HAND_DISTANCE = 0.32
HOW_START_HOLD_SECONDS = 0.25
HOW_ROTATION_CHANGE = 0.16
HOW_GESTURE_TIMEOUT = 2.5
HOW_MEMORY_SECONDS = 5.0
YOU_HOLD_SECONDS = 0.20
YOU_INDEX_RATIO = 1.05
YOU_FOLDED_RATIO = 1.15
# MediaPipe z becomes more negative toward the camera. Require the index
# fingertip to be clearly in front of its MCP, with little 2-D extension.
YOU_CAMERA_Z_MIN = 0.035
YOU_CAMERA_DIRECTION_RATIO = 0.65
HOW_YOU_COOLDOWN_SECONDS = 1.2
HOW_YOU_DISPLAY_SECONDS = 1.8

# ===================== HOW / YOU HELPERS =====================
# HOW sequence: start with a closed fist and an upright thumb on each hand;
# then open both hands and move/turn them outward.
HOW_HAND_TOUCH_PALM_WIDTH_RATIO = 1.50
HOW_MIN_OUTWARD_GAP_CHANGE = 0.020
HOW_ROTATION_HOLD_SECONDS = 0.15
HOW_FIST_FINGER_RATIO = 1.12
HOW_THUMB_UP_MIN_DY = 0.012


def landmark_distance_3d(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def how_joint_angle(a, b, c):
    """3-D angle at joint b; near 180 degrees is straight."""
    ab = (a.x-b.x, a.y-b.y, a.z-b.z)
    cb = (c.x-b.x, c.y-b.y, c.z-b.z)
    dot = sum(x*y for x, y in zip(ab, cb))
    norm_ab = math.sqrt(sum(x*x for x in ab))
    norm_cb = math.sqrt(sum(x*x for x in cb))
    denom = norm_ab * norm_cb
    if denom < 1e-8:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / denom))))


def how_thumb_extended(hand):
    """Thumb tip extends beyond the thumb IP joint away from the wrist."""
    tip_from_wrist = landmark_distance_3d(hand[4], hand[0])
    ip_from_wrist = landmark_distance_3d(hand[3], hand[0])
    return tip_from_wrist > ip_from_wrist * 1.08


def how_fist_thumb_up(hand):
    """Starting HOW pose: four fingers folded into a fist and thumb pointing up."""
    wrist = hand[0]
    # The four non-thumb fingertips should remain close to the palm/wrist,
    # behind their corresponding PIP joints.
    fingers_folded = all(
        landmark_distance_3d(hand[tip], wrist)
        < landmark_distance_3d(hand[pip], wrist) * HOW_FIST_FINGER_RATIO
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )
    # In image coordinates, upward means a smaller y value. Requiring a
    # mostly vertical thumb avoids treating a sideways thumb as thumbs-up.
    thumb_dx = hand[4].x - hand[3].x
    thumb_dy = hand[4].y - hand[3].y
    thumb_points_up = (
        thumb_dy <= -HOW_THUMB_UP_MIN_DY
        and abs(thumb_dy) >= abs(thumb_dx) * 0.60
        and landmark_distance_3d(hand[4], wrist)
            > landmark_distance_3d(hand[3], wrist) * 1.03
    )
    return fingers_folded and thumb_points_up


def how_both_hands_open(hand1, hand2):
    """After the fist start, all four long fingers on both hands are open."""
    return is_open_for_want(hand1) and is_open_for_want(hand2)


def palm_normal_vector(hand):
    """Return a normalized 3-D palm normal using wrist, index MCP and pinky MCP."""
    a, b, c = hand[0], hand[5], hand[17]
    ab = (b.x-a.x, b.y-a.y, b.z-a.z)
    ac = (c.x-a.x, c.y-a.y, c.z-a.z)
    normal = (
        ab[1]*ac[2] - ab[2]*ac[1],
        ab[2]*ac[0] - ab[0]*ac[2],
        ab[0]*ac[1] - ab[1]*ac[0],
    )
    length = math.sqrt(sum(v*v for v in normal))
    if length < 1e-8:
        return None
    return tuple(v/length for v in normal)


def vector_angle_degrees(a, b):
    if a is None or b is None:
        return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def how_palm_orientation_score(hand):
    """Standalone HOW palm-plane orientation score, normalized to [0, 1]."""
    a, b, c = hand[0], hand[5], hand[17]
    ab = (b.x-a.x, b.y-a.y, b.z-a.z)
    ac = (c.x-a.x, c.y-a.y, c.z-a.z)
    nx = ab[1]*ac[2] - ab[2]*ac[1]
    ny = ab[2]*ac[0] - ab[0]*ac[2]
    nz = ab[0]*ac[1] - ab[1]*ac[0]
    norm = math.sqrt(nx*nx + ny*ny + nz*nz)
    return abs(nz) / norm if norm > 1e-8 else 0.0


def how_hands_touching(hand1, hand2):
    c1, c2 = get_hand_center(hand1), get_hand_center(hand2)
    gap = math.hypot(c1[0]-c2[0], c1[1]-c2[1])
    palm_width_1 = landmark_distance(hand1[5], hand1[17])
    palm_width_2 = landmark_distance(hand2[5], hand2[17])
    average_palm_width = (palm_width_1 + palm_width_2) / 2.0
    max_gap = max(0.045, average_palm_width * HOW_HAND_TOUCH_PALM_WIDTH_RATIO)
    return gap <= max_gap, gap


def is_you_gesture(hand):
    """YOU: index finger points toward the camera; other fingers are folded."""
    wrist = hand[0]
    index_extended = (
        landmark_distance_3d(hand[8], wrist)
        > landmark_distance_3d(hand[6], wrist) * YOU_INDEX_RATIO
    )
    middle_folded = (
        landmark_distance_3d(hand[12], wrist)
        < landmark_distance_3d(hand[10], wrist) * YOU_FOLDED_RATIO
    )
    ring_folded = (
        landmark_distance_3d(hand[16], wrist)
        < landmark_distance_3d(hand[14], wrist) * YOU_FOLDED_RATIO
    )
    pinky_folded = (
        landmark_distance_3d(hand[20], wrist)
        < landmark_distance_3d(hand[18], wrist) * YOU_FOLDED_RATIO
    )

    # MediaPipe z becomes more negative toward the camera.
    index_z_toward_camera = hand[5].z - hand[8].z
    index_xy_length = math.hypot(hand[8].x-hand[5].x,
                                 hand[8].y-hand[5].y)
    points_toward_camera = (
        index_z_toward_camera >= YOU_CAMERA_Z_MIN
        and index_z_toward_camera >= index_xy_length * YOU_CAMERA_DIRECTION_RATIO
    )
    return (index_extended and middle_folded and ring_folded
            and pinky_folded and points_toward_camera)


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
    """REPEAT pose: index extended upward; middle, ring and little fingers folded."""
    wrist = hand[0]
    def d(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)
    index_extended = d(hand[8], wrist) > d(hand[6], wrist) * 1.03
    other_fingers_folded = all(
        d(hand[tip], wrist) < d(hand[pip], wrist) * 1.18
        for tip, pip in ((12, 10), (16, 14), (20, 18))
    )
    # REPEAT is the upward-pointing index pose, not the camera-directed YOU pose.
    index_dx = hand[8].x - hand[5].x
    index_dy = hand[8].y - hand[5].y
    points_upward = index_dy < -0.02 and abs(index_dy) >= abs(index_dx) * 0.55
    return index_extended and other_fingers_folded and points_upward


def landmark_distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states_from_wrist(hand):
    return [
        landmark_distance(hand[tip], hand[0]) > landmark_distance(hand[pip], hand[0]) * 1.08
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    ]


def is_i_gesture(hand):
    states = finger_states_from_wrist(hand)
    return states[3] and not any(states[:3])


def is_talk_shape(hand):
    wrist = hand[0]
    index_ok = landmark_distance(hand[8], wrist) > landmark_distance(hand[6], wrist) * 1.03
    middle_ok = landmark_distance(hand[12], wrist) > landmark_distance(hand[10], wrist) * 1.03
    ring_folded = landmark_distance(hand[16], wrist) < landmark_distance(hand[14], wrist) * 1.18
    pinky_folded = landmark_distance(hand[20], wrist) < landmark_distance(hand[18], wrist) * 1.18
    return index_ok and middle_ok and ring_folded and pinky_folded


def to_index_only_pose(hand):
    """TO pose: index extended; middle, ring and pinky folded."""
    wrist = hand[0]
    index_extended = landmark_distance(hand[8], wrist) > landmark_distance(hand[6], wrist) * 1.03
    middle_folded = landmark_distance(hand[12], wrist) < landmark_distance(hand[10], wrist) * 1.18
    ring_folded = landmark_distance(hand[16], wrist) < landmark_distance(hand[14], wrist) * 1.18
    pinky_folded = landmark_distance(hand[20], wrist) < landmark_distance(hand[18], wrist) * 1.18
    return index_extended and middle_folded and ring_folded and pinky_folded


def to_finger_orientation(hand):
    """Index direction from MCP to fingertip in normalized image coordinates."""
    return hand[8].x - hand[5].x, hand[8].y - hand[5].y


def find_to_vertical_hand(hands):
    """Find exactly one hand whose index finger points vertically upward."""
    candidates = []
    for hand in hands:
        if not to_index_only_pose(hand):
            continue
        dx, dy = to_finger_orientation(hand)
        if dy < 0 and abs(dx) < abs(dy) * 0.55:
            candidates.append(hand)
    return candidates[0] if len(candidates) == 1 else None


def find_to_horizontal_hand(hands, vertical_hand):
    """Find the other index finger pointing horizontally toward the vertical fingertip."""
    vertical_tip = vertical_hand[8]
    candidates = []
    for hand in hands:
        if hand is vertical_hand or not to_index_only_pose(hand):
            continue
        dx, dy = to_finger_orientation(hand)
        if abs(dx) < abs(dy) * 1.5:
            continue
        horizontal_tip = hand[8]
        if (vertical_tip.x - horizontal_tip.x) * dx <= 0:
            continue
        candidates.append(hand)
    return candidates[0] if len(candidates) == 1 else None


def is_open_for_want(hand):
    return all(finger_states_from_wrist(hand))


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
    last_i_time = -I_WANT_TALK_COOLDOWN
    last_want_time = -I_WANT_TALK_COOLDOWN
    last_talk_time = -I_WANT_TALK_COOLDOWN
    last_to_time = -TO_COOLDOWN_SECONDS
    to_previous_gap = None
    to_approach_detected = False
    to_near_start = None
    to_display_until = 0.0
    to_status = "SHOW ONE VERTICAL AND ONE HORIZONTAL INDEX"
    i_display_until = want_display_until = talk_display_until = 0.0
    want_history = deque()
    talk_history = deque()
    talk_direction = 0
    talk_extreme = None
    talk_reversals = 0
    i_status = want_status = talk_status = "READY"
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
    # HOW / YOU detector state
    how_state = "WAITING"
    how_close_since = None
    how_start_gap = 0.0
    how_rotation_since = None
    how_gesture_start = 0.0
    how_pending_until = 0.0
    you_since = None
    last_how_you_time = -HOW_YOU_COOLDOWN_SECONDS
    how_display_until = 0.0
    you_display_until = 0.0
    are_you_display_until = 0.0
    how_you_status = "SHOW BOTH HANDS FOR HOW"

    last_timestamp_ms = 0

    print("="*60)
    print("COMBINED HAND GESTURE RECOGNITION")
    print("COME: two index fingers outward -> curve inward")
    print("GO: two index fingers inward -> curve outward")
    print("HELLO: open palm wave left-right")
    print("GOODBYE: hand beside face, fold/open twice")
    print("I: pinky only | WANT: two open hands move together | TALK: two fingers left-right")
    print("REPEAT: index finger circle")
    print("REPEAT: show one index finger and draw one complete circle")
    print("TO: one index vertical; other index horizontal moves to touch it")
    print("HOW: start with closed fists and thumbs up; open both hands and turn outward")
    print("YOU: index points toward camera, other fingers folded | HOW then YOU = ARE YOU")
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
            if how_pending_until and now > how_pending_until:
                how_pending_until = 0.0
                you_since = None
                how_you_status = "HOW memory expired"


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
            to_trigger = False
            to_status = "SHOW ONE VERTICAL AND ONE HORIZONTAL INDEX"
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
                # HOW: closed fists with thumbs pointing up, held together;
                # then open both hands and move/turn them outward.
                how_h1, how_h2 = sorted(
                    hands[:2], key=lambda h: get_hand_center(h)[0]
                )
                how_start_pose_ok = (
                    how_fist_thumb_up(how_h1) and how_fist_thumb_up(how_h2)
                )
                how_open_ok = how_both_hands_open(how_h1, how_h2)
                how_touching, how_gap = how_hands_touching(how_h1, how_h2)

                if how_state == "WAITING":
                    if how_start_pose_ok and how_touching:
                        how_close_since = now if how_close_since is None else how_close_since
                        how_you_status = "HOW: hold both fists together, thumbs up"
                        if now - how_close_since >= HOW_START_HOLD_SECONDS:
                            how_state = "ROTATE"
                            how_gesture_start = now
                            how_start_gap = how_gap
                            how_rotation_since = None
                            how_you_status = "HOW: open both hands and move/turn outward"
                    else:
                        how_close_since = None
                        if not how_start_pose_ok:
                            how_you_status = "HOW: close fingers into fists; point both thumbs up"
                        else:
                            how_you_status = "HOW: bring the two thumbs-up fists together"

                elif how_state == "ROTATE":
                    if now - how_gesture_start > HOW_GESTURE_TIMEOUT:
                        how_state = "WAITING"
                        how_close_since = None
                        how_rotation_since = None
                        how_you_status = "HOW timed out - start with thumbs-up fists"
                    else:
                        outward_change = how_gap - how_start_gap
                        outward_ok = outward_change >= HOW_MIN_OUTWARD_GAP_CHANGE
                        # Do not require the fist shape to remain: opening the
                        # fingers is the second, intentional phase of HOW.
                        if how_open_ok and outward_ok:
                            how_rotation_since = now if how_rotation_since is None else how_rotation_since
                            how_you_status = (
                                f"HOW: both hands OPEN; outward movement {outward_change:.3f}"
                            )
                            if now - how_rotation_since >= HOW_ROTATION_HOLD_SECONDS:
                                if now - last_how_you_time >= HOW_YOU_COOLDOWN_SECONDS:
                                    print("HOW")
                                    speak_gesture("HOW")
                                    last_how_you_time = now
                                    how_display_until = now + HOW_YOU_DISPLAY_SECONDS
                                how_pending_until = now + HOW_MEMORY_SECONDS
                                how_state = "WAITING"
                                how_close_since = None
                                how_rotation_since = None
                                you_since = None
                                how_you_status = "HOW detected - now show YOU"
                        else:
                            how_rotation_since = None
                            if not how_open_ok:
                                how_you_status = "HOW: open both hands fully"
                            else:
                                how_you_status = (
                                    f"HOW: move both open hands outward | "
                                    f"GAP CHANGE {outward_change:.3f}/{HOW_MIN_OUTWARD_GAP_CHANGE:.3f}"
                                )

                # Keep WANT independent: do not collect its movement history
                # while the two-hand HOW sequence is active.
                if (how_state != "ROTATE" and is_open_for_want(hands[0]) and is_open_for_want(hands[1])):
                    centers = [get_hand_center(h) for h in hands[:2]]
                    separation = math.hypot(
                        centers[0][0] - centers[1][0],
                        centers[0][1] - centers[1][1]
                    )
                    want_history.append((now, separation))
                    while want_history and now - want_history[0][0] > WANT_HISTORY_SECONDS:
                        want_history.popleft()

                    if len(want_history) >= WANT_MIN_SAMPLES:
                        start_sep = want_history[0][1]
                        current_sep = want_history[-1][1]
                        closing = (start_sep - current_sep) / max(start_sep, 1e-6)
                        if (start_sep >= WANT_MIN_START_SEPARATION
                                and closing >= WANT_MIN_CLOSING_RATIO
                                and now - last_want_time >= I_WANT_TALK_COOLDOWN):
                            last_want_time = now
                            want_display_until = now + I_WANT_TALK_DISPLAY_SECONDS
                            want_history.clear()
                            print("WANT!")
                            speak_gesture("WANT")
                            want_status = "WANT DETECTED!"
                        else:
                            want_status = f"WANT: HANDS CLOSING {max(0, closing) * 100:.0f}%"
                    else:
                        want_status = f"WANT: MOVE HANDS TOGETHER ({len(want_history)}/{WANT_MIN_SAMPLES})"
                else:
                    want_history.clear()
                    want_status = "WANT: SHOW TWO OPEN HANDS"

                # TO: one index points vertically upward; the other points
                # horizontally toward it and moves until the fingertips meet.
                to_vertical_hand = find_to_vertical_hand(hands[:2])
                to_horizontal_hand = (
                    find_to_horizontal_hand(hands[:2], to_vertical_hand)
                    if to_vertical_hand is not None else None
                )

                if to_vertical_hand is not None and to_horizontal_hand is not None:
                    vertical_tip = to_vertical_hand[8]
                    horizontal_tip = to_horizontal_hand[8]
                    to_gap = landmark_distance(vertical_tip, horizontal_tip)

                    vertical_tip_px = xy(vertical_tip, width, height)
                    horizontal_tip_px = xy(horizontal_tip, width, height)
                    cv2.line(frame, vertical_tip_px, horizontal_tip_px, (255, 0, 255), 3)
                    cv2.circle(frame, vertical_tip_px, 8, (255, 255, 0), -1)
                    cv2.circle(frame, horizontal_tip_px, 8, (255, 0, 255), -1)

                    if to_previous_gap is not None:
                        if to_previous_gap - to_gap >= TO_MIN_APPROACH_CHANGE:
                            to_approach_detected = True

                    if to_gap <= TO_NEAR_TOUCH_DISTANCE:
                        if to_near_start is None:
                            to_near_start = now
                        to_status = "FINGERTIPS CLOSE - HOLD"
                        if (to_approach_detected
                                and now - to_near_start >= TO_HOLD_NEAR_SECONDS
                                and now - last_to_time >= TO_COOLDOWN_SECONDS):
                            to_trigger = True
                            last_to_time = now
                            to_display_until = now + TO_DISPLAY_SECONDS
                            to_approach_detected = False
                            to_near_start = None
                            print("TO!")
                            speak_gesture("TO")
                            to_status = "TO DETECTED!"
                    else:
                        to_near_start = None
                        to_status = "MOVE HORIZONTAL INDEX TOWARD VERTICAL INDEX"
                    to_previous_gap = to_gap
                else:
                    to_previous_gap = None
                    to_approach_detected = False
                    to_near_start = None
                    if to_vertical_hand is None:
                        to_status = "POINT ONE INDEX VERTICALLY UP"
                    else:
                        to_status = "POINT OTHER INDEX HORIZONTALLY TOWARD IT"

                talk_history.clear()
                talk_direction = 0
                talk_extreme = None
                talk_reversals = 0
                talk_status = "USE ONE HAND FOR TALK"
                i_status = "USE ONE HAND FOR I"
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

            # HOW requires two hands throughout its starting and rotation phases.
            if len(hands) < 2 and how_state == "ROTATE":
                how_state = "WAITING"
                how_close_since = None
                how_rotation_since = None
                how_you_status = "HOW reset - show both hands again"

            # Single-hand HELLO/GOODBYE use the first detected hand if present.
            if hands:
                hand = hands[0]
                # REPEAT is intentionally evaluated only with exactly one hand.
                if len(hands) == 1:
                    # YOU: index points toward camera, remaining three fingers folded.
                    if is_you_gesture(hand):
                        you_since = now if you_since is None else you_since
                        how_you_status = "YOU shape detected - hold briefly"
                        if now - you_since >= YOU_HOLD_SECONDS:
                            if now - last_how_you_time >= HOW_YOU_COOLDOWN_SECONDS:
                                if how_pending_until and now <= how_pending_until:
                                    print("ARE YOU")
                                    speak_gesture("ARE YOU")
                                    are_you_display_until = now + HOW_YOU_DISPLAY_SECONDS
                                    how_pending_until = 0.0
                                else:
                                    print("YOU")
                                    speak_gesture("YOU")
                                    you_display_until = now + HOW_YOU_DISPLAY_SECONDS
                                last_how_you_time = now
                            you_since = None
                            how_you_status = "YOU detected"
                    else:
                        you_since = None
                        if how_pending_until and now <= how_pending_until:
                            how_you_status = "HOW remembered - point index finger toward camera for YOU"
                        else:
                            how_you_status = "YOU: point index toward camera, fold other fingers"

                    # I: pinky extended, other three fingers folded.
                    if is_i_gesture(hand) and now-last_i_time >= I_WANT_TALK_COOLDOWN:
                        last_i_time = now
                        i_display_until = now+I_WANT_TALK_DISPLAY_SECONDS
                        i_status = "I DETECTED!"
                        print("I!")
                        speak_gesture("I")
                    else:
                        i_status = "SHOW PINKY ONLY"

                    # TALK: index + middle extended; track left/right reversals.
                    if is_talk_shape(hand):
                        tx = get_hand_center(hand)[0]
                        talk_history.append((now, tx))
                        while talk_history and now-talk_history[0][0] > TALK_HISTORY_SECONDS:
                            talk_history.popleft()
                        if talk_extreme is None:
                            talk_extreme = tx
                        elif talk_direction == 0:
                            delta = tx-talk_extreme
                            if abs(delta) >= TALK_SWING:
                                talk_direction = 1 if delta > 0 else -1
                                talk_extreme = tx
                        elif talk_direction > 0:
                            if tx > talk_extreme:
                                talk_extreme = tx
                            elif talk_extreme-tx >= TALK_SWING:
                                talk_direction = -1
                                talk_reversals += 1
                                talk_extreme = tx
                        else:
                            if tx < talk_extreme:
                                talk_extreme = tx
                            elif tx-talk_extreme >= TALK_SWING:
                                talk_direction = 1
                                talk_reversals += 1
                                talk_extreme = tx
                        if talk_reversals >= TALK_REQUIRED_REVERSALS and now-last_talk_time >= I_WANT_TALK_COOLDOWN:
                            last_talk_time = now
                            talk_display_until = now+I_WANT_TALK_DISPLAY_SECONDS
                            talk_history.clear()
                            talk_direction = 0
                            talk_extreme = None
                            talk_reversals = 0
                            print("TALK!")
                            speak_gesture("TALK")
                            talk_status = "TALK DETECTED!"
                        else:
                            talk_status = f"MOVE LEFT-RIGHT | REVERSALS {talk_reversals}/{TALK_REQUIRED_REVERSALS}"
                    else:
                        talk_history.clear()
                        talk_direction = 0
                        talk_extreme = None
                        talk_reversals = 0
                        talk_status = "SHOW INDEX + MIDDLE; FOLD OTHER TWO"

                    want_history.clear()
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
                you_since = None
                if how_state == "ROTATE" and now - how_gesture_start > HOW_GESTURE_TIMEOUT:
                    how_state = "WAITING"
                    how_close_since = None
                    how_rotation_since = None
                if how_pending_until and now <= how_pending_until:
                    how_you_status = "HOW remembered - show YOU"
                else:
                    how_you_status = "SHOW BOTH HANDS FOR HOW"
                to_previous_gap = None
                to_approach_detected = False
                to_near_start = None
                to_status = "SHOW BOTH HANDS"
                want_history.clear()
                talk_history.clear()
                talk_direction = 0
                talk_extreme = None
                talk_reversals = 0
                i_status = talk_status = "NO HAND"
                want_status = "SHOW TWO OPEN HANDS"
                repeat_detector.reset_tracking()
                repeat_detector.status = "NO HAND"
                repeat_status = repeat_detector.status
                wave_history.clear()
                goodbye_trigger, goodbye_status, fold_cycles = goodbye_detector.update(
                    "UNKNOWN",False,now,hand_present=False)

            # Result overlay: show most recent active label with clear priority.
            if now < are_you_display_until:
                active_gesture = "ARE YOU"
            elif now < how_display_until:
                active_gesture = "HOW"
            elif now < you_display_until:
                active_gesture = "YOU"
            elif now < i_display_until:
                active_gesture = "I"
            elif now < want_display_until:
                active_gesture = "WANT"
            elif now < talk_display_until:
                active_gesture = "TALK"
            elif now < to_display_until:
                active_gesture = "TO"
            elif now < repeat_display_until:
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
                    (f"HOW/YOU: {how_you_status}",(25,510)),
                    (f"I: {i_status}",(25,390)),
                    (f"WANT: {want_status}",(25,420)),
                    (f"TALK: {talk_status}",(25,450)),
                    (f"TO: {to_status}",(25,480)),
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
            if now < i_display_until:
                cv2.putText(frame,"I!",(25,height-305),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)
            if now < want_display_until:
                cv2.putText(frame,"WANT!",(25,height-355),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)
            if now < talk_display_until:
                cv2.putText(frame,"TALK!",(25,height-405),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)
            if now < to_display_until:
                cv2.putText(frame,"TO!",(25,height-455),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),4)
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
