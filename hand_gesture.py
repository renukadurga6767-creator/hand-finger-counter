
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


# ==================================================
# HAND CONNECTIONS
# ==================================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==================================================
# DISTANCE
# ==================================================

def distance_between_points(p1, p2):

    dx = p1.x - p2.x
    dy = p1.y - p2.y

    return math.sqrt(dx * dx + dy * dy)


def get_palm_size(landmarks):

    # Wrist to middle finger MCP
    return distance_between_points(
        landmarks[0],
        landmarks[9]
    )


# ==================================================
# FINGER STATES
# ==================================================

def get_finger_states(landmarks):

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    fingers_up = []

    for tip, pip in zip(finger_tips, finger_pips):

        if landmarks[tip].y < landmarks[pip].y:
            fingers_up.append(True)
        else:
            fingers_up.append(False)

    return fingers_up


def is_thumb_extended(landmarks):

    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    index_base = landmarks[5]

    tip_distance = abs(thumb_tip.x - index_base.x)
    joint_distance = abs(thumb_joint.x - index_base.x)

    return tip_distance > joint_distance


def is_fingers_closed(landmarks):

    fingers_up = get_finger_states(landmarks)

    return not any(fingers_up)


# ==================================================
# SIGN A
# ==================================================

def is_a_handshape(landmarks):

    fingers_closed = is_fingers_closed(landmarks)
    thumb_extended = is_thumb_extended(landmarks)

    return fingers_closed and thumb_extended


def thumb_tip_distance(hand1, hand2):

    return distance_between_points(
        hand1[4],
        hand2[4]
    )


# ==================================================
# SIGN B
# ==================================================

def is_sign_b(landmarks):

    fingers_up = get_finger_states(landmarks)

    # All four fingers extended
    if not all(fingers_up):
        return False

    finger_tips = [
        landmarks[8],
        landmarks[12],
        landmarks[16],
        landmarks[20]
    ]

    max_finger_distance = 0.0

    # Find maximum pairwise fingertip distance
    for i in range(len(finger_tips)):

        for j in range(i + 1, len(finger_tips)):

            current_distance = distance_between_points(
                finger_tips[i],
                finger_tips[j]
            )

            max_finger_distance = max(
                max_finger_distance,
                current_distance
            )

    palm_size = get_palm_size(landmarks)

    if palm_size <= 0:
        return False

    normalized_finger_distance = (
        max_finger_distance / palm_size
    )

    fingers_grouped = (
        normalized_finger_distance
        < B_FINGER_GROUP_THRESHOLD
    )

    # Thumb tip near ring finger base
    thumb_tip = landmarks[4]
    ring_finger_base = landmarks[13]

    thumb_ring_distance = distance_between_points(
        thumb_tip,
        ring_finger_base
    )

    normalized_thumb_distance = (
        thumb_ring_distance / palm_size
    )

    thumb_near_ring_base = (
        normalized_thumb_distance
        < B_THUMB_RING_BASE_THRESHOLD
    )

    return fingers_grouped and thumb_near_ring_base


# ==================================================
# SIGN C
# ==================================================

def is_sign_c(landmarks):

    fingers_up = get_finger_states(landmarks)

    # At least 3 fingers must be curled
    curled_fingers = sum(
        not state for state in fingers_up
    )

    if curled_fingers < 3:
        return False

    palm_size = get_palm_size(landmarks)

    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]

    finger_tips = [
        landmarks[8],
        landmarks[12],
        landmarks[16],
        landmarks[20]
    ]

    # Thumb-to-fingertip distances normalized by palm size
    gaps = [
        distance_between_points(thumb_tip, tip) / palm_size
        for tip in finger_tips
    ]

    # Thumb must be separated from the fingertips
    gap_from_all_tips = all(
        gap > C_MIN_GAP_THRESHOLD
        for gap in gaps
    )

    # Thumb-index gap must not be too large
    index_gap_ok = (
        gaps[0] < C_MAX_GAP_THRESHOLD
    )

    # Reject a thumb pointing strongly upward
    thumb_vertical = (
        thumb_joint.y - thumb_tip.y
    ) / palm_size

    thumb_not_up = (
        thumb_vertical
        < C_THUMB_UP_REJECTION_THRESHOLD
    )

    return (
        curled_fingers >= 3
        and gap_from_all_tips
        and index_gap_ok
        and thumb_not_up
    )


# ==================================================
# SIGN D
# ==================================================

def is_sign_d(landmarks):

    fingers_up = get_finger_states(landmarks)

    index_up = fingers_up[0]
    middle_up = fingers_up[1]
    ring_up = fingers_up[2]
    pinky_up = fingers_up[3]

    # Index extended; other fingers curled
    d_finger_pattern = (
        index_up
        and not middle_up
        and not ring_up
        and not pinky_up
    )

    if not d_finger_pattern:
        return False

    palm_size = get_palm_size(landmarks)

    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]
    middle_finger_base = landmarks[9]

    thumb_distance = distance_between_points(
        thumb_tip,
        middle_finger_base
    )

    normalized_thumb_distance = (
        thumb_distance / palm_size
    )

    return (
        normalized_thumb_distance
        < D_THUMB_FOLD_THRESHOLD
    )


# ==================================================
# SIGN E
# ==================================================

def is_sign_e(landmarks):

    fingers_up = get_finger_states(landmarks)

    # All four fingers must be curled
    if any(fingers_up):
        return False

    palm_size = get_palm_size(landmarks)

    if palm_size <= 0:
        return False

    thumb_tip = landmarks[4]

    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]

    # Index, middle, and ring fingertips
    tips = [
        index_tip,
        middle_tip,
        ring_tip
    ]

    # Average fingertip cluster position
    avg_tip_x = sum(tip.x for tip in tips) / len(tips)
    avg_tip_y = sum(tip.y for tip in tips) / len(tips)

    # Thumb distance from average fingertip position
    cluster_distance = math.sqrt(
        (thumb_tip.x - avg_tip_x) ** 2
        + (thumb_tip.y - avg_tip_y) ** 2
    ) / palm_size

    thumb_near_cluster = (
        cluster_distance
        < E_THUMB_TIP_DISTANCE_THRESHOLD
    )

    # Image Y increases downward
    thumb_below_cluster = (
        thumb_tip.y > avg_tip_y
    )

    # Thumb must be close to each of the selected fingertips
    individual_gaps = [
        distance_between_points(thumb_tip, tip) / palm_size
        for tip in tips
    ]

    thumb_near_tips = all(
        gap < E_THUMB_TIP_DISTANCE_THRESHOLD
        for gap in individual_gaps
    )

    return (
        thumb_near_cluster
        and thumb_below_cluster
        and thumb_near_tips
    )


# ==================================================
# CLASSIFY GESTURE
# ==================================================

def classify_gesture(landmarks):

    fingers_up = get_finger_states(landmarks)

    index_up, middle_up, ring_up, pinky_up = fingers_up

    thumb_extended = is_thumb_extended(landmarks)

    # Sign B
    if is_sign_b(landmarks):
        return "SIGN B"

    # Sign E
    if is_sign_e(landmarks):
        return "SIGN E"

    # Sign C
    if is_sign_c(landmarks):
        return "SIGN C"

    # Sign D
    if is_sign_d(landmarks):
        return "SIGN D"

    # Fist
    if not any(fingers_up) and not thumb_extended:
        return "FIST"

    # Open palm
    if all(fingers_up):
        return "OPEN PALM"

    # Peace
    if (
        index_up
        and middle_up
        and not ring_up
        and not pinky_up
    ):
        return "PEACE"

    # Thumbs up
    if thumb_extended and not any(fingers_up):
        return "THUMBS UP"

    return "UNKNOWN"


# ==================================================
# DRAW HAND
# ==================================================

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape
    points = []

    # Convert normalized landmarks to pixels
    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw skeleton connections
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw landmark points
    for point in points:

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )

    return points


# ==================================================
# MAIN
# ==================================================

def main():

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS
    )

    landmarker = vision.HandLandmarker.create_from_options(
        options
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        print("Error: Could not open camera")
        landmarker.close()
        return

    print("Hand Gesture Recognition Started!")
    print("Recognized: A, B, C, D, E")
    print("Press q to quit.")

    start_time = time.monotonic()
    gesture_history = deque(maxlen=5)

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            # Run hand landmark detection
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            gesture = "NO HAND"

            if result.hand_landmarks:

                detected_hands = result.hand_landmarks

                # ==================================
                # TWO-HAND SIGN A
                # ==================================

                if len(detected_hands) == 2:

                    hand1 = detected_hands[0]
                    hand2 = detected_hands[1]

                    hand1_a = is_a_handshape(hand1)
                    hand2_a = is_a_handshape(hand2)

                    thumbs_distance = thumb_tip_distance(
                        hand1,
                        hand2
                    )

                    thumbs_close = (
                        thumbs_distance
                        < THUMB_TIP_DISTANCE_THRESHOLD
                    )

                    if hand1_a and hand2_a and thumbs_close:

                        gesture = "SIGN A"

                    else:

                        # Check specific letters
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

                # ==================================
                # SINGLE-HAND CLASSIFICATION
                # ==================================

                else:

                    gesture = classify_gesture(
                        detected_hands[0]
                    )

                # ==================================
                # DRAW HANDS
                # ==================================

                for hand_landmarks in detected_hands:

                    points = draw_hand(
                        frame,
                        hand_landmarks
                    )

                    wrist_x, wrist_y = points[0]

                    cv2.putText(
                        frame,
                        gesture,
                        (wrist_x - 40, wrist_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )

            # ==================================
            # STABILIZATION
            # ==================================

            gesture_history.append(gesture)

            stable_gesture = Counter(
                gesture_history
            ).most_common(1)[0][0]

            # ==================================
            # MAIN DISPLAY
            # ==================================

            cv2.putText(
                frame,
                f"GESTURE: {stable_gesture}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                3
            )

            # ==================================
            # OUTPUT MESSAGES
            # ==================================

            if stable_gesture == "SIGN A":
                message = "SIGN A DETECTED!"

            elif stable_gesture == "SIGN B":
                message = "SIGN B DETECTED!"

            elif stable_gesture == "SIGN C":
                message = "SIGN C DETECTED!"

            elif stable_gesture == "SIGN D":
                message = "SIGN D DETECTED!"

            elif stable_gesture == "SIGN E":
                message = "SIGN E DETECTED!"

            elif stable_gesture == "FIST":
                message = "Fist detected"

            elif stable_gesture == "OPEN PALM":
                message = "STOP!"

            elif stable_gesture == "PEACE":
                message = "Peace!"

            elif stable_gesture == "THUMBS UP":
                message = "Everything is OK!"

            else:
                message = "Gesture not recognized"

            cv2.putText(
                frame,
                message,
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "AI Hand Gesture Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()

        print("Hand Gesture Recognition Closed.")


if __name__ == "__main__":
    main()
