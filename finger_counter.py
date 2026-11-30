
import cv2
import mediapipe as mp
import math
import time

from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 2


# ==========================================
# HAND SKELETON CONNECTIONS
# ==========================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==========================================
# DISTANCE CALCULATION
# ==========================================

def distance(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


# ==========================================
# FINGER COUNTING ALGORITHM
# ==========================================

def count_fingers(landmarks):

    fingers = 0

    # ---- Thumb detection ----
    # Compare thumb tip distance from index finger base
    # with thumb joint distance from index finger base.

    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]
    index_base = landmarks[5]

    tip_distance = distance(thumb_tip, index_base)
    joint_distance = distance(thumb_joint, index_base)

    if tip_distance > joint_distance:
        fingers += 1


    # ---- Other four fingers ----

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):

        # In image coordinates, smaller y means higher on the screen.
        if landmarks[tip].y < landmarks[pip].y:
            fingers += 1

    return fingers


# ==========================================
# DRAW HAND LANDMARKS
# ==========================================

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape

    points = []

    # Convert normalized coordinates into pixel coordinates
    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))


    # Draw skeleton lines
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


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    # Initialize MediaPipe model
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


    # Open webcam
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        print("Error: Could not open camera")
        landmarker.close()
        return


    print("Finger Counter Started!")
    print("Press 'q' to quit.")

    start_time = time.monotonic()

    # Store finger counts from the last 5 frames
    count_history = deque(maxlen=5)


    try:

        while True:

            # Capture frame
            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break


            # Mirror image
            frame = cv2.flip(frame, 1)


            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )


            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )


            # Generate timestamp
            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )


            # Run AI inference
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )


            total_fingers = 0


            # Process detected hands
            if result.hand_landmarks:

                for hand_landmarks in result.hand_landmarks:

                    # Count fingers
                    fingers = count_fingers(hand_landmarks)

                    total_fingers += fingers

                    # Draw skeleton
                    points = draw_hand(
                        frame,
                        hand_landmarks
                    )

                    # Display count near wrist
                    wrist_x, wrist_y = points[0]

                    cv2.putText(
                        frame,
                        f"Fingers: {fingers}",
                        (wrist_x - 40, wrist_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )


            # ==========================================
            # COUNT STABILIZATION (5-FRAME HISTORY)
            # ==========================================

            # Store current raw count
            count_history.append(total_fingers)

            # Select the most frequent count in recent frames
            stable_count = Counter(count_history).most_common(1)[0][0]


            # ==========================================
            # DISPLAY TOTAL FINGER COUNT
            # ==========================================

            cv2.putText(
                frame,
                f"TOTAL FINGERS: {stable_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                3
            )


            # Display no-hand message
            if not result.hand_landmarks:

                cv2.putText(
                    frame,
                    "No hand detected",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )


            # Display frame
            cv2.imshow(
                "AI Finger Counter",
                frame
            )


            # Quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


    finally:

        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()

        print("Finger Counter Closed.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
