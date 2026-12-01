import cv2
import mediapipe as mp
import time
import math
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================================================
# CONFIGURATION
# ==================================================
MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 1

# WAVE / HELLO tuning
WAVE_HISTORY_SECONDS = 2.0
WAVE_DIRECTION_CHANGE_THRESHOLD = 0.045  # normalized frame width
WAVE_MIN_DIRECTION_CHANGES = 3
WAVE_COOLDOWN_SECONDS = 2.0

# ==================================================
# HAND CONNECTIONS
# ==================================================
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

# ==================================================
# HAND GEOMETRY / OPEN-PALM CHECK
# ==================================================
def get_finger_states(landmarks):
    """Return whether index, middle, ring and pinky fingers are extended."""
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    return [landmarks[tip].y < landmarks[pip].y
            for tip, pip in zip(finger_tips, finger_pips)]


def is_thumb_extended(landmarks):
    # A simple horizontal-distance heuristic suitable for a palm facing camera.
    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    index_base = landmarks[5]
    tip_distance = abs(thumb_tip.x - index_base.x)
    joint_distance = abs(thumb_joint.x - index_base.x)
    return tip_distance > joint_distance


def is_open_hand(landmarks):
    return all(get_finger_states(landmarks)) and is_thumb_extended(landmarks)



def get_hand_center(landmarks):
    # Average wrist and palm MCP landmarks for a relatively stable center.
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
# WAVE / HELLO DETECTION
# ==================================================
def detect_wave(hand_landmarks, history, last_hello_time, now, frame_width):
    """Detect a wave using horizontal movement with reversal hysteresis."""
    if not is_open_hand(hand_landmarks):
        history.clear()
        return False, "OPEN HAND TEST FAILED", 0, 0.0


    center_x, center_y = get_hand_center(hand_landmarks)
    history.append((now, center_x))
    while history and now - history[0][0] > WAVE_HISTORY_SECONDS:
        history.popleft()


    if now - last_hello_time < WAVE_COOLDOWN_SECONDS:
        return False, "COOLDOWN", 0, 0.0


    # Use a reversal-based detector: move a minimum distance in one direction,
    # then a minimum distance in the opposite direction to count a wave swing.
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
        else:  # direction == -1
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

    print("HELLO / WAVE gesture recognition started!")
    print("Show an open palm and wave left-right several times.")
    print("Press q to quit.")

    start_time = time.monotonic()
    wave_history = deque()
    last_hello_time = -WAVE_COOLDOWN_SECONDS
    hello_display_until = 0.0



    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame")
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)



            gesture = "NO HAND"
            status = "SHOW HAND"
            direction_changes = 0
            horizontal_movement = 0.0
            open_hand_status = False

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                points = draw_hand(frame, landmarks)
                open_hand_status = is_open_hand(landmarks)

                if open_hand_status:
                    gesture = "OPEN PALM"
                    detected, status, direction_changes, horizontal_movement = detect_wave(
                        landmarks, wave_history, last_hello_time,
                        time.monotonic(), frame_width
                    )
                    if detected:
                        gesture = "HELLO"
                        last_hello_time = time.monotonic()
                        hello_display_until = time.monotonic() + 1.5
                else:
                    wave_history.clear()
                    status = "OPEN HAND TEST FAILED"
                    gesture = "UNKNOWN HAND"

                wrist_x, wrist_y = points[0]
                cv2.putText(frame, gesture, (wrist_x - 50, wrist_y - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            else:
                wave_history.clear()

            if time.monotonic() < hello_display_until:
                gesture = "HELLO"
                status = "HELLO DETECTED!"

            cv2.putText(frame, f"GESTURE: {gesture}", (25, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            message = "HELLO!" if gesture == "HELLO" else (
                "Wave your open palm left-right" if open_hand_status else "Show an open palm")
            cv2.putText(frame, message, (25, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0, 255, 0), 2)

            # Debug overlay
            cv2.putText(frame, f"OPEN HAND: {'YES' if open_hand_status else 'NO'}",
                        (25, frame_height - 110), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"HISTORY: {len(wave_history)} | DIRECTION CHANGES: {direction_changes}/{WAVE_MIN_DIRECTION_CHANGES}",
                        (25, frame_height - 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"HORIZONTAL SHIFT: {horizontal_movement:+.3f}",
                        (25, frame_height - 145), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"STATUS: {status}", (25, frame_height - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("AI Hand Gesture - HELLO Wave", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("HELLO gesture recognition closed.")


if __name__ == "__main__":
    main()
