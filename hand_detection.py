import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -------------------------------
# Configuration
# -------------------------------

MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
MAX_HANDS = 2


# 21 hand landmarks connected to form a skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                 # Palm connection
]


def draw_hand(frame, landmarks):
    """Draw hand landmarks and connections on the frame."""

    height, width, _ = frame.shape

    points = []

    # Convert normalized landmark coordinates to pixel coordinates
    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    # Draw connections between landmarks
    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw individual landmark points
    for point in points:
        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )


def main():

    # -------------------------------
    # Create MediaPipe Hand Landmarker
    # -------------------------------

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


    # -------------------------------
    # Open webcam
    # -------------------------------

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Could not open camera")
        landmarker.close()
        return

    print("Hand detection started!")
    print("Press 'q' to quit.")

    start_time = time.monotonic()


    # -------------------------------
    # Main processing loop
    # -------------------------------

    try:

        while True:

            # Capture frame
            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Mirror frame for natural interaction
            frame = cv2.flip(frame, 1)

            # OpenCV uses BGR; MediaPipe expects RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Convert frame to MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Video timestamp in milliseconds
            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            # AI inference
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # If hands are detected
            if result.hand_landmarks:

                for hand_landmarks in result.hand_landmarks:

                    # Draw 21 landmarks and skeleton
                    draw_hand(frame, hand_landmarks)

                cv2.putText(
                    frame,
                    "Hand Detected",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "No Hand Detected",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            # Display processed frame
            cv2.imshow(
                "AI Hand Detection",
                frame
            )

            # Quit when q is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        # Release resources
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()

        print("Hand detection stopped.")


if __name__ == "__main__":
    main()