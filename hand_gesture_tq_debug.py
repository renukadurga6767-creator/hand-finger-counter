import cv2
import mediapipe as mp
import time
import math
from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================================================
# CONFIGURATION
# ==================================================
MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 2

# ---------------- SIGN A ----------------
THUMB_TIP_DISTANCE_THRESHOLD = 0.15

# ---------------- SIGN B ----------------
B_FINGER_GROUP_THRESHOLD = 0.75
B_THUMB_RING_BASE_THRESHOLD = 0.60

# ---------------- SIGN C ----------------
C_MIN_GAP_THRESHOLD = 0.35
C_MAX_GAP_THRESHOLD = 0.90
C_THUMB_UP_REJECTION_THRESHOLD = 0.20
# ---------------- SIGN D ----------------
D_THUMB_FOLD_THRESHOLD = 0.65
# ---------------- SIGN E ----------------
E_THUMB_TIP_DISTANCE_THRESHOLD = 0.55



# ---------------- THANK YOU (DYNAMIC) ----------------
THANK_YOU_HISTORY_SECONDS = 1.25
THANK_YOU_OUTWARD_THRESHOLD = 0.30   # normalized by face width
THANK_YOU_DOWNWARD_THRESHOLD = 0.05   # normalized by face height
THANK_YOU_COOLDOWN_SECONDS = 1.5
THANK_YOU_START_RADIUS = 0.55         # normalized by face width

# Debug overlay values for THANK YOU detector
thank_you_debug = {"face": "UNKNOWN", "open_hand": "UNKNOWN", "near_chin": "UNKNOWN", "history": 0, "outward": "N/A", "down": "N/A", "status": "WAITING"}



# ==================================================
# HAND CONNECTIONS
# ==================================================
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]


# ==================================================
# DISTANCE / HAND GEOMETRY
# ==================================================
def distance_between_points(p1, p2):
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    return math.sqrt(dx * dx + dy * dy)


def get_palm_size(landmarks):
    # Wrist to middle finger MCP
    return distance_between_points(landmarks[0], landmarks[9])


def get_hand_center(landmarks):
    # Average wrist and palm MCP landmarks; more stable than a fingertip.
    ids = [0, 5, 9, 13, 17]
    return (
        sum(landmarks[i].x for i in ids) / len(ids),
        sum(landmarks[i].y for i in ids) / len(ids)
    )


# ==================================================
# FINGER STATES
# ==================================================
def get_finger_states(landmarks):
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    fingers_up = []
    for tip, pip in zip(finger_tips, finger_pips):
        fingers_up.append(landmarks[tip].y < landmarks[pip].y)
    return fingers_up



def is_thumb_extended(landmarks):
    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    index_base = landmarks[5]
    tip_distance = abs(thumb_tip.x - index_base.x)
    joint_distance = abs(thumb_joint.x - index_base.x)
    return tip_distance > joint_distance



def is_fingers_closed(landmarks):
    return not any(get_finger_states(landmarks))



def is_open_hand_for_thank_you(landmarks):
    # Require four fingers extended and the thumb extended away from the palm.
    return all(get_finger_states(landmarks)) and is_thumb_extended(landmarks)



# ==================================================
# SIGN A
# ==================================================
def is_a_handshape(landmarks):
    fingers_closed = is_fingers_closed(landmarks)
    thumb_extended = is_thumb_extended(landmarks)
    return fingers_closed and thumb_extended



def thumb_tip_distance(hand1, hand2):
    return distance_between_points(hand1[4], hand2[4])



# ==================================================
# SIGN B
# ==================================================
def is_sign_b(landmarks):
    fingers_up = get_finger_states(landmarks)
    if not all(fingers_up):
        return False

    finger_tips = [landmarks[8], landmarks[12], landmarks[16], landmarks[20]]
    max_finger_distance = 0.0
    for i in range(len(finger_tips)):
        for j in range(i + 1, len(finger_tips)):
            current_distance = distance_between_points(finger_tips[i], finger_tips[j])
            max_finger_distance = max(max_finger_distance, current_distance)

    palm_size = get_palm_size(landmarks)
    if palm_size <= 0:
        return False

    normalized_finger_distance = max_finger_distance / palm_size
    fingers_grouped = normalized_finger_distance < B_FINGER_GROUP_THRESHOLD

    thumb_tip = landmarks[4]
    ring_finger_base = landmarks[13]
    thumb_ring_distance = distance_between_points(thumb_tip, ring_finger_base)
    normalized_thumb_distance = thumb_ring_distance / palm_size
    thumb_near_ring_base = normalized_thumb_distance < B_THUMB_RING_BASE_THRESHOLD
    return fingers_grouped and thumb_near_ring_base



# ==================================================
# SIGN C
# ==================================================
def is_sign_c(landmarks):
    fingers_up = get_finger_states(landmarks)
    curled_fingers = sum(not state for state in fingers_up)
    if curled_fingers < 3:
        return False

    palm_size = get_palm_size(landmarks)
    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    finger_tips = [landmarks[8], landmarks[12], landmarks[16], landmarks[20]]
    gaps = [distance_between_points(thumb_tip, tip) / palm_size for tip in finger_tips]
    gap_from_all_tips = all(gap > C_MIN_GAP_THRESHOLD for gap in gaps)
    index_gap_ok = gaps[0] < C_MAX_GAP_THRESHOLD
    thumb_vertical = (thumb_joint.y - thumb_tip.y) / palm_size
    thumb_not_up = thumb_vertical < C_THUMB_UP_REJECTION_THRESHOLD

    return (curled_fingers >= 3 and gap_from_all_tips and index_gap_ok and thumb_not_up)



# ==================================================
# SIGN D
# ==================================================
def is_sign_d(landmarks):
    fingers_up = get_finger_states(landmarks)
    index_up, middle_up, ring_up, pinky_up = fingers_up
    d_finger_pattern = index_up and not middle_up and not ring_up and not pinky_up
    if not d_finger_pattern:
        return False

    palm_size = get_palm_size(landmarks)
    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]
    middle_finger_base = landmarks[9]
    thumb_distance = distance_between_points(thumb_tip, middle_finger_base)
    normalized_thumb_distance = thumb_distance / palm_size
    return normalized_thumb_distance < D_THUMB_FOLD_THRESHOLD



# ==================================================
# SIGN E
# ==================================================
def is_sign_e(landmarks):
    fingers_up = get_finger_states(landmarks)
    if any(fingers_up):
        return False


    palm_size = get_palm_size(landmarks)
    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]
    tips = [landmarks[8], landmarks[12], landmarks[16]]
    avg_tip_x = sum(tip.x for tip in tips) / len(tips)
    avg_tip_y = sum(tip.y for tip in tips) / len(tips)

    cluster_distance = math.sqrt(
        (thumb_tip.x - avg_tip_x) ** 2 + (thumb_tip.y - avg_tip_y) ** 2
    ) / palm_size
    thumb_near_cluster = cluster_distance < E_THUMB_TIP_DISTANCE_THRESHOLD
    thumb_below_cluster = thumb_tip.y > avg_tip_y
    individual_gaps = [distance_between_points(thumb_tip, tip) / palm_size for tip in tips]
    thumb_near_tips = all(gap < E_THUMB_TIP_DISTANCE_THRESHOLD for gap in individual_gaps)

    return thumb_near_cluster and thumb_below_cluster and thumb_near_tips



# ==================================================
# THANK YOU: DYNAMIC MOVEMENT RECOGNITION
# ==================================================
def detect_thank_you_movement(hand_landmarks, face_box, movement_history, last_trigger_time, now):
    """Recognize an open hand moving outward and slightly downward from chin area.
    Updates thank_you_debug so the live webcam overlay shows why it is not triggering.
    """
    thank_you_debug["face"] = "DETECTED" if face_box is not None else "LOST"
    thank_you_debug["open_hand"] = "YES" if is_open_hand_for_thank_you(hand_landmarks) else "NO"
    thank_you_debug["near_chin"] = "NO"
    thank_you_debug["history"] = len(movement_history)
    thank_you_debug["outward"] = "N/A"
    thank_you_debug["down"] = "N/A"
    thank_you_debug["status"] = "WAITING"

    if face_box is None:
        movement_history.clear()
        thank_you_debug["status"] = "FACE NOT DETECTED"
        return False
    if not is_open_hand_for_thank_you(hand_landmarks):
        movement_history.clear()
        thank_you_debug["status"] = "OPEN HAND TEST FAILED"
        return False

    x, y, w, h = face_box
    hand_x, hand_y = get_hand_center(hand_landmarks)
    frame_x, frame_y = hand_x, hand_y
    chin_x = (x + w / 2) / face_frame_width
    chin_y = (y + h * 0.82) / face_frame_height


    start_distance = math.sqrt(
        ((frame_x - chin_x) * face_frame_width / w) ** 2
        + ((frame_y - chin_y) * face_frame_height / h) ** 2
    )
    near_chin = start_distance < THANK_YOU_START_RADIUS
    thank_you_debug["near_chin"] = "YES" if near_chin else "NO"

    movement_history.append((now, frame_x, frame_y, near_chin))
    while movement_history and now - movement_history[0][0] > THANK_YOU_HISTORY_SECONDS:
        movement_history.popleft()
    thank_you_debug["history"] = len(movement_history)


    if now - last_trigger_time < THANK_YOU_COOLDOWN_SECONDS:
        thank_you_debug["status"] = "COOLDOWN"
        return False


    for old_time, old_x, old_y, old_near_chin in movement_history:
        if not old_near_chin or now - old_time < 0.15:
            continue
        old_radial = math.sqrt(
            ((old_x - chin_x) * face_frame_width / w) ** 2
            + ((old_y - chin_y) * face_frame_height / h) ** 2
        )
        new_radial = math.sqrt(
            ((frame_x - chin_x) * face_frame_width / w) ** 2
            + ((frame_y - chin_y) * face_frame_height / h) ** 2
        )
        outward_amount = new_radial - old_radial
        downward_amount = (frame_y - old_y) * face_frame_height / h
        thank_you_debug["outward"] = f"{outward_amount:.2f}/{THANK_YOU_OUTWARD_THRESHOLD:.2f}"
        thank_you_debug["down"] = f"{downward_amount:.2f}/{THANK_YOU_DOWNWARD_THRESHOLD:.2f}"
        outward_motion = outward_amount > THANK_YOU_OUTWARD_THRESHOLD
        downward_motion = downward_amount > THANK_YOU_DOWNWARD_THRESHOLD
        if outward_motion and downward_motion:
            movement_history.clear()
            thank_you_debug["status"] = "TRIGGERED"
            thank_you_debug["history"] = 0
            return True
        thank_you_debug["status"] = "MOVEMENT THRESHOLD NOT MET"

    if not near_chin:
        thank_you_debug["status"] = "MOVE HAND NEAR CHIN"
    elif len(movement_history) < 2:
        thank_you_debug["status"] = "COLLECTING MOVEMENT"
    else:
        thank_you_debug["status"] = "WAITING FOR OUTWARD + DOWN"
    return False


# ==================================================
# CLASSIFY GESTURE
# ==================================================
def classify_gesture(landmarks):
    fingers_up = get_finger_states(landmarks)
    index_up, middle_up, ring_up, pinky_up = fingers_up
    thumb_extended = is_thumb_extended(landmarks)



    if is_sign_b(landmarks):
        return "SIGN B"
    if is_sign_e(landmarks):
        return "SIGN E"
    if is_sign_c(landmarks):
        return "SIGN C"
    if is_sign_d(landmarks):
        return "SIGN D"

    if not any(fingers_up) and not thumb_extended:
        return "FIST"
    if all(fingers_up):
        return "OPEN PALM"
    if index_up and middle_up and not ring_up and not pinky_up:
        return "PEACE"
    if thumb_extended and not any(fingers_up):
        return "THUMBS UP"
    return "UNKNOWN"



# ==================================================
# DRAW HAND
# ==================================================
def draw_hand(frame, landmarks):
    height, width, _ = frame.shape
    points = []
    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 5, (0, 0, 255), -1)
    return points



# ==================================================
# MAIN
# ==================================================
def main():
    global face_frame_width, face_frame_height

    face_frame_width = 1
    face_frame_height = 1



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



    # OpenCV's built-in Haar face detector (no additional model download).
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("Hand Gesture Recognition Started!")
    print("Recognized: A, B, C, D, E, THANK YOU")
    print("THANK YOU: open hand near chin, move outward and slightly down")
    print("Press q to quit.")



    start_time = time.monotonic()
    gesture_history = deque(maxlen=5)
    thank_you_history = deque()
    last_thank_you_time = -THANK_YOU_COOLDOWN_SECONDS
    latest_face_box = None

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to capture frame")
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            face_frame_width = frame_width
            face_frame_height = frame_height

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            # Do not reuse an old face box if the face is not detected this frame.
            latest_face_box = None
            if len(faces) > 0:
                # Use the largest detected face in frame.
                latest_face_box = max(faces, key=lambda r: r[2] * r[3])

            # Draw face/chin guide when face is detected.
            if latest_face_box is not None:
                fx, fy, fw, fh = latest_face_box
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 180, 0), 2)
                chin_point = (fx + fw // 2, fy + int(fh * 0.82))
                cv2.circle(frame, chin_point, 6, (255, 180, 0), -1)
                cv2.putText(frame, "CHIN AREA", (fx, fy + fh + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            gesture = "NO HAND"
            thank_you_detected = False
            if result.hand_landmarks:
                detected_hands = result.hand_landmarks

                # Two-hand SIGN A first.
                if len(detected_hands) == 2:
                    hand1, hand2 = detected_hands[0], detected_hands[1]
                    hand1_a = is_a_handshape(hand1)
                    hand2_a = is_a_handshape(hand2)
                    thumbs_distance = thumb_tip_distance(hand1, hand2)
                    thumbs_close = thumbs_distance < THUMB_TIP_DISTANCE_THRESHOLD
                    if hand1_a and hand2_a and thumbs_close:
                        gesture = "SIGN A"
                    else:
                        if is_sign_b(hand1) or is_sign_b(hand2):
                            gesture = "SIGN B"
                        elif is_sign_e(hand1) or is_sign_e(hand2):
                            gesture = "SIGN E"
                        elif is_sign_c(hand1) or is_sign_c(hand2):
                            gesture = "SIGN C"
                        elif is_sign_d(hand1) or is_sign_d(hand2):
                            gesture = "SIGN D"
                        else:
                            gesture = classify_gesture(hand1)
                else:
                    gesture = classify_gesture(detected_hands[0])

                # THANK YOU is currently tracked with one hand to avoid mixing
                # trajectories when two hands are visible (e.g., SIGN A).
                if len(detected_hands) == 1 and latest_face_box is not None:
                    if detect_thank_you_movement(
                        detected_hands[0], latest_face_box, thank_you_history,
                        last_thank_you_time, time.monotonic()
                    ):
                        thank_you_detected = True
                        last_thank_you_time = time.monotonic()
                        gesture = "THANK YOU"

                # Draw hand landmarks and labels.
                for hand_landmarks in detected_hands:
                    points = draw_hand(frame, hand_landmarks)
                    wrist_x, wrist_y = points[0]
                    cv2.putText(frame, gesture, (wrist_x - 40, wrist_y - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            else:
                thank_you_history.clear()

            if thank_you_detected:
                gesture_history.clear()
                gesture_history.append("THANK YOU")
            else:
                gesture_history.append(gesture)

            stable_gesture = Counter(gesture_history).most_common(1)[0][0]

            cv2.putText(frame, f"GESTURE: {stable_gesture}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

            output_messages = {
                "SIGN A": "SIGN A DETECTED!",
                "SIGN B": "SIGN B DETECTED!",
                "SIGN C": "SIGN C DETECTED!",
                "SIGN D": "SIGN D DETECTED!",
                "SIGN E": "SIGN E DETECTED!",
                "FIST": "Fist detected",
                "OPEN PALM": "STOP!",
                "PEACE": "Peace!",
                "THUMBS UP": "Everything is OK!",
                "THANK YOU": "THANK YOU DETECTED!"
            }
            message = output_messages.get(stable_gesture, "Gesture not recognized")
            cv2.putText(frame, message, (30, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

            # THANK YOU debug overlay
            debug_lines = [
                f"THANK YOU DEBUG | FACE: {thank_you_debug['face']}",
                f"OPEN HAND: {thank_you_debug['open_hand']} | NEAR CHIN: {thank_you_debug['near_chin']}",
                f"HISTORY: {thank_you_debug['history']} | OUTWARD: {thank_you_debug['outward']} | DOWN: {thank_you_debug['down']}",
                f"STATUS: {thank_you_debug['status']}"
            ]
            for i, debug_text in enumerate(debug_lines):
                cv2.putText(frame, debug_text, (30, frame_height - 100 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("AI Hand Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("Hand Gesture Recognition Closed.")


if __name__ == "__main__":
    main()
