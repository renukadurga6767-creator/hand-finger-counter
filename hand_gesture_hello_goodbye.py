import cv2
import mediapipe as mp
import time
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================================================
# CONFIGURATION
# ==================================================
MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 1

# HELLO / WAVE tuning (working original settings)
WAVE_HISTORY_SECONDS = 2.0
WAVE_DIRECTION_CHANGE_THRESHOLD = 0.045
WAVE_MIN_DIRECTION_CHANGES = 3
WAVE_COOLDOWN_SECONDS = 2.0
HELLO_DISPLAY_SECONDS = 1.5

# GOODBYE tuning (working interruption-tolerant settings)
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


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# ==================================================
# HAND GEOMETRY AND SHARED FUNCTIONS
# ==================================================
def get_finger_states(landmarks):
    """Return extended states for index, middle, ring and pinky."""
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return [landmarks[tip].y < landmarks[pip].y
            for tip, pip in zip(tips, pips)]


def is_thumb_extended(landmarks):
    # Original HELLO detector's horizontal-distance heuristic.
    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    index_base = landmarks[5]
    tip_distance = abs(thumb_tip.x - index_base.x)
    joint_distance = abs(thumb_joint.x - index_base.x)
    return tip_distance > joint_distance


def is_open_hand_for_hello(landmarks):
    # Preserve HELLO's stricter open-palm test: all 4 fingers + thumb.
    return all(get_finger_states(landmarks)) and is_thumb_extended(landmarks)



def get_hand_center(landmarks):
    ids = [0, 5, 9, 13, 17]
    return (sum(landmarks[i].x for i in ids) / len(ids),
            sum(landmarks[i].y for i in ids) / len(ids))



def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)
    return points



# ==================================================
# HELLO / WAVE DETECTION (original working algorithm)
# ==================================================
def detect_wave(hand_landmarks, history, last_hello_time, now, frame_width):
    """Detect a wave through horizontal direction reversals with hysteresis."""
    if not is_open_hand_for_hello(hand_landmarks):
        history.clear()
        return False, "OPEN HAND TEST FAILED", 0, 0.0



    center_x, center_y = get_hand_center(hand_landmarks)
    history.append((now, center_x))
    while history and now - history[0][0] > WAVE_HISTORY_SECONDS:
        history.popleft()



    if now - last_hello_time < WAVE_COOLDOWN_SECONDS:
        return False, "COOLDOWN", 0, 0.0



    threshold = WAVE_DIRECTION_CHANGE_THRESHOLD
    direction_changes = 0
    direction = 0
    anchor_x = history[0][1] if history else center_x
    last_extreme_x = anchor_x
    movement = center_x - anchor_x



    for _, x in list(history)[1:]:
        if direction == 0:
            dx = x - anchor_x
            if abs(dx) >= threshold:
                direction = 1 if dx > 0 else -1
                last_extreme_x = x
                anchor_x = x
        elif direction == 1:
            if x > last_extreme_x:
                last_extreme_x = x
            elif last_extreme_x - x >= threshold:
                direction = -1
                direction_changes += 1
                anchor_x = x
                last_extreme_x = x
        else:
            if x < last_extreme_x:
                last_extreme_x = x
            elif x - last_extreme_x >= threshold:
                direction = 1
                direction_changes += 1
                anchor_x = x
                last_extreme_x = x

    if history:
        movement = center_x - history[0][1]

    if direction_changes >= WAVE_MIN_DIRECTION_CHANGES:
        history.clear()
        return True, "WAVE DETECTED", direction_changes, movement


    return False, "WAVE HAND LEFT-RIGHT", direction_changes, movement



# ==================================================
# GOODBYE: FINGER FOLDING STATE MACHINE (working updated logic)
# ==================================================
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
    hand_px, hand_py = hx * frame_width, hy * frame_height
    vertical_ok = fy - 0.10 * fh <= hand_py <= fy + 0.95 * fh
    left_gap = (fx - hand_px) / fw
    right_gap = (hand_px - (fx + fw)) / fw
    beside_left = FACE_SIDE_MARGIN <= left_gap <= FACE_SIDE_MAX_DISTANCE
    beside_right = FACE_SIDE_MARGIN <= right_gap <= FACE_SIDE_MAX_DISTANCE
    return vertical_ok and (beside_left or beside_right)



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
        # Ignore transition/no-hand frames rather than resetting the state candidate.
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
        # Face-side location is required to start; afterward briefly tolerate
        # tracking/position fluctuations while the sequence is in progress.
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
        if now - self.last_trigger_time < COOLDOWN_SECONDS:
            remaining = COOLDOWN_SECONDS - (now - self.last_trigger_time)
            return False, f"COOLDOWN {remaining:.1f}s", self.fold_cycles

        if self.sequence_started and now - self.sequence_start_time > GESTURE_TIMEOUT_SECONDS:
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
                    detected = True
                    self.last_trigger_time = now
                    self.reset_sequence()
                    return True, "GOODBYE DETECTED!", REQUIRED_FOLD_CYCLES
                self.waiting_for = "FOLDED"
                return False, "OPEN - FOLD AGAIN", self.fold_cycles
            return False, "OPEN FINGERS", self.fold_cycles



        return detected, "READY", self.fold_cycles



# ==================================================
# MAIN APPLICATION - BOTH GESTURES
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

    wave_history = deque()
    last_hello_time = -WAVE_COOLDOWN_SECONDS
    hello_display_until = 0.0
    goodbye_display_until = 0.0
    hello_direction_changes = 0
    hello_movement = 0.0

    print("=" * 58)
    print("HELLO + GOODBYE GESTURE RECOGNITION")
    print("HELLO: Show open palm and wave left-right")
    print("GOODBYE: Hand beside face, open-fold-open-fold-open")
    print("Press Q to quit")
    print("=" * 58)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame")
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()

            # Face detection used by Goodbye only.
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
            hello_gesture = False
            goodbye_gesture = False
            hello_status = "SHOW HAND"
            goodbye_status = "NO HAND"
            hello_direction_changes = 0
            hello_movement = 0.0

            if result.hand_landmarks:
                hand_detected = True
                landmarks = result.hand_landmarks[0]
                points = draw_hand(frame, landmarks)
                center = get_hand_center(landmarks)
                extended_count = get_extended_count(landmarks)
                folded_count = get_folded_count(landmarks)
                hand_state = get_hand_state(landmarks)
                beside_face = hand_near_side_of_face(center, face_box, width, height)
                cx, cy = int(center[0] * width), int(center[1] * height)
                cv2.circle(frame, (cx, cy), 8, (255, 0, 255), -1)

                # Run Goodbye state machine. When it has begun, suppress HELLO
                # wave detection to prevent the two gesture detectors interfering.
                goodbye_gesture, goodbye_status, fold_cycles = goodbye_detector.update(
                    hand_state, beside_face, now, hand_present=True
                )
                if goodbye_gesture:
                    print("GOODBYE GESTURE DETECTED!")
                    goodbye_display_until = now + GOODBYE_DISPLAY_SECONDS
                    wave_history.clear()

                # HELLO is only processed when the Goodbye sequence is inactive
                # and the hand is an open palm, using the original wave detector.
                if not goodbye_detector.sequence_started and not goodbye_gesture:
                    if is_open_hand_for_hello(landmarks):
                        hello_gesture, hello_status, hello_direction_changes, hello_movement = detect_wave(
                            landmarks, wave_history, last_hello_time, now, width
                        )
                        if hello_gesture:
                            print("HELLO / WAVE GESTURE DETECTED!")
                            last_hello_time = now
                            hello_display_until = now + HELLO_DISPLAY_SECONDS
                    else:
                        wave_history.clear()
                        hello_status = "OPEN HAND TEST FAILED"
                else:
                    wave_history.clear()
                    hello_status = "GOODBYE SEQUENCE ACTIVE"
            else:
                wave_history.clear()
                goodbye_gesture, goodbye_status, fold_cycles = goodbye_detector.update(
                    "UNKNOWN", False, now, hand_present=False
                )
                hello_status = "NO HAND"

            # Labels and diagnostic overlay.
            active_gesture = "HELLO" if now < hello_display_until else (
                "GOODBYE" if now < goodbye_display_until else "NONE"
            )
            cv2.putText(frame, f"GESTURE: {active_gesture}", (25, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            if active_gesture == "HELLO":
                message = "HELLO!"
            elif active_gesture == "GOODBYE":
                message = "GOODBYE!"
            else:
                message = "HELLO: wave open palm | GOODBYE: fold fingers by face"
            cv2.putText(frame, message, (25, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

            debug_lines = [
                (f"FACE: {'YES' if face_detected else 'NO'}", (25, 130), (0, 255, 255)),
                (f"HAND: {'YES' if hand_detected else 'NO'}", (25, 160), (0, 255, 255)),
                (f"HAND STATE: {hand_state}", (25, 190), (255, 255, 0)),
                (f"FINGERS EXTENDED/FOLDED: {extended_count}/{folded_count}", (25, 220), (0, 255, 255)),
                (f"GOODBYE CYCLES: {fold_cycles}/{REQUIRED_FOLD_CYCLES}", (25, 250), (0, 255, 255)),
                (f"GOODBYE STATUS: {goodbye_status}", (25, 280), (0, 255, 0)),
                (f"HELLO STATUS: {hello_status}", (25, 310), (0, 255, 255)),
                (f"WAVE CHANGES: {hello_direction_changes}/{WAVE_MIN_DIRECTION_CHANGES}", (25, 340), (0, 255, 255)),
                (f"HORIZONTAL SHIFT: {hello_movement:+.3f}", (25, 370), (0, 255, 255)),
            ]
            for text, position, color in debug_lines:
                cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if now < goodbye_display_until:
                cv2.putText(frame, "GOODBYE!", (25, height - 55), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 255), 4)
            if now < hello_display_until:
                cv2.putText(frame, "HELLO!", (25, height - 105), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 0), 4)

            cv2.imshow("AI Hand Gestures - HELLO + GOODBYE", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("HELLO + GOODBYE gesture recognition closed.")


if __name__ == "__main__":
    main()
