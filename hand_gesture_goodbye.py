import cv2
import mediapipe as mp
import time
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================================================
# CONFIGURATION
# ==================================================
MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 1

# Face position (only required to START the gesture)
FACE_SIDE_MARGIN = 0.10
FACE_SIDE_MAX_DISTANCE = 0.85

# Finger state detection
MIN_FINGERS_EXTENDED = 3
MIN_FINGERS_FOLDED = 3

# Timing
STATE_STABLE_SECONDS = 0.12
GESTURE_TIMEOUT_SECONDS = 5.5
COOLDOWN_SECONDS = 1.5
GOODBYE_DISPLAY_SECONDS = 2.5
FACE_POSITION_GRACE_SECONDS = 0.75
HAND_LOST_GRACE_SECONDS = 0.60
REQUIRED_FOLD_CYCLES = 2

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# ==================================================
# HAND GEOMETRY
# ==================================================
def get_hand_center(landmarks):
    ids = [0, 5, 9, 13, 17]
    return (sum(landmarks[i].x for i in ids) / len(ids),
            sum(landmarks[i].y for i in ids) / len(ids))

# ==================================================
# FINGER STATES
# ==================================================
def get_finger_states(landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in zip(tips, pips)]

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

# ==================================================
# FACE POSITION
# ==================================================
def hand_near_side_of_face(center, face_box, frame_width, frame_height):
    if face_box is None:
        return False
    fx, fy, fw, fh = face_box
    hx, hy = center
    hand_px, hand_py = hx * frame_width, hy * frame_height
    vertical_ok = fy - 0.10 * fh <= hand_py <= fy + 0.95 * fh
    left_gap = (fx - hand_px) / fw
    right_gap = (hand_px - (fx + fw)) / fw
    beside_left = FACE_SIDE_MARGIN <= left_gap <= FACE_SIDE_MAX_DISTANCE
    beside_right = FACE_SIDE_MARGIN <= right_gap <= FACE_SIDE_MAX_DISTANCE
    return vertical_ok and (beside_left or beside_right)


# ==================================================
# DRAW HAND
# ==================================================
def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)
    return points


# ==================================================
# GOODBYE DETECTOR: tolerate brief tracking/position drops
# ==================================================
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
        # TRANSITION frames are ignored instead of clearing the candidate.
        if current_state not in ("OPEN", "FOLDED"):
            return self.stable_state
        if current_state != self.state_candidate:
            self.state_candidate = current_state
            self.state_candidate_start = now
            return self.stable_state
        if now - self.state_candidate_start >= STATE_STABLE_SECONDS:
            self.stable_state = current_state
        return self.stable_state

    def update(self, current_state, beside_face, now, hand_present=True):
        detected = False


        # During a sequence, brief hand/face tracking interruptions do not
        # immediately restart it. Face-side position is locked after starting.
        valid_position = hand_present and (beside_face or self.sequence_started)
        if not valid_position:
            if self.invalid_since is None:
                self.invalid_since = now
            grace = HAND_LOST_GRACE_SECONDS if not hand_present else FACE_POSITION_GRACE_SECONDS
            if now - self.invalid_since > grace:
                self.reset_sequence()
            if self.sequence_started:
                return False, "TRACKING INTERRUPTION - CONTINUE", self.fold_cycles
            return False, "PLACE HAND BESIDE FACE", self.fold_cycles
        else:
            self.invalid_since = None



        stable_state = self.update_stable_state(current_state, now)

        # Cooldown prevents repeated triggers from one held pose.
        if now - self.last_trigger_time < COOLDOWN_SECONDS:
            remaining = COOLDOWN_SECONDS - (now - self.last_trigger_time)
            return False, f"COOLDOWN {remaining:.1f}s", self.fold_cycles



        if self.sequence_started and now - self.sequence_start_time > GESTURE_TIMEOUT_SECONDS:
            self.reset_sequence()
            return False, "TIMEOUT - START OPEN HAND", 0



        # Start only when an open palm is detected beside the face.
        if not self.sequence_started:
            if stable_state == "OPEN" and beside_face and hand_present:
                self.sequence_started = True
                self.sequence_start_time = now
                self.fold_cycles = 0
                self.waiting_for = "FOLDED"
                return False, "STARTED - FOLD FINGERS", self.fold_cycles
            return False, "SHOW OPEN HAND BESIDE FACE", self.fold_cycles



        # Count a fold, then require reopening before the next fold.
        if self.waiting_for == "FOLDED":
            if stable_state == "FOLDED":
                self.fold_cycles += 1
                self.waiting_for = "OPEN"
                return False, f"FOLD {self.fold_cycles}/{REQUIRED_FOLD_CYCLES} - OPEN", self.fold_cycles
            return False, "FOLD FINGERS", self.fold_cycles



        if self.waiting_for == "OPEN":
            if stable_state == "OPEN":
                if self.fold_cycles >= REQUIRED_FOLD_CYCLES:
                    detected = True
                    self.last_trigger_time = now
                    self.reset_sequence()
                    return True, "GOODBYE DETECTED!", REQUIRED_FOLD_CYCLES
                self.waiting_for = "FOLDED"
                return False, "OPEN - FOLD AGAIN", self.fold_cycles
            return False, "OPEN FINGERS", self.fold_cycles


        return detected, "READY", self.fold_cycles


# ==================================================
# MAIN
# ==================================================
def main():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Error: Could not open camera")
        landmarker.close()
        return

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    goodbye_detector = GoodbyeDetector()
    start_time = time.monotonic()
    last_goodbye_detected_time = 0.0


    print("=" * 50)
    print("GOODBYE GESTURE DETECTOR (INTERRUPTION-TOLERANT)")
    print("Sequence: Open -> Fold -> Open -> Fold -> Open")
    print("Keep your hand beside your face to START; brief tracking drops are tolerated.")
    print("Press Q to quit.")
    print("=" * 50)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame")
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            face_box = max(faces, key=lambda r: r[2] * r[3]) if len(faces) else None
            face_detected = face_box is not None
            if face_box is not None:
                fx, fy, fw, fh = face_box
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 180, 0), 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((now - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            hand_detected = False
            extended_count = 0
            folded_count = 0
            beside_face = False
            hand_state = "NO HAND"
            gesture_detected = False
            fold_cycles = goodbye_detector.fold_cycles
            status = "NO HAND"

            if result.hand_landmarks:
                hand_detected = True
                landmarks = result.hand_landmarks[0]
                center = get_hand_center(landmarks)
                extended_count = get_extended_count(landmarks)
                folded_count = get_folded_count(landmarks)
                hand_state = get_hand_state(landmarks)
                beside_face = hand_near_side_of_face(center, face_box, width, height)
                draw_hand(frame, landmarks)
                cx, cy = int(center[0] * width), int(center[1] * height)
                cv2.circle(frame, (cx, cy), 8, (255, 0, 255), -1)

            gesture_detected, status, fold_cycles = goodbye_detector.update(
                hand_state if hand_detected else "UNKNOWN",
                beside_face,
                now,
                hand_present=hand_detected
            )
            if gesture_detected:
                print("GOODBYE GESTURE DETECTED!")
                last_goodbye_detected_time = now

            # Debug information
            debug_lines = [
                (f"FACE: {'YES' if face_detected else 'NO'}", (25, 35), (0, 255, 255)),
                (f"HAND: {'YES' if hand_detected else 'NO'}", (25, 65), (0, 255, 255)),
                (f"FINGERS EXTENDED: {extended_count}/4", (25, 95), (0, 255, 255)),
                (f"FINGERS FOLDED: {folded_count}/4", (25, 125), (0, 255, 255)),
                (f"HAND STATE: {hand_state}", (25, 155), (255, 255, 0)),
                (f"BESIDE FACE: {'YES' if beside_face else 'NO'}", (25, 185), (0, 255, 255)),
                (f"FOLD CYCLES: {fold_cycles}/{REQUIRED_FOLD_CYCLES}", (25, 215), (0, 255, 255)),
                (f"STATUS: {status}", (25, 255), (0, 255, 0)),
            ]
            for text, position, color in debug_lines:
                cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


            if now - last_goodbye_detected_time <= GOODBYE_DISPLAY_SECONDS:
                cv2.putText(frame, "GOODBYE!", (25, 310), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 255), 4)

            cv2.imshow("AI Gesture - GOODBYE (Finger Folding)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("GOODBYE detector closed.")


if __name__ == "__main__":
    main()
