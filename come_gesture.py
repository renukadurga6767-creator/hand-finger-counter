import cv2
import mediapipe as mp
import math
import time
from collections import deque

# ---------------- CONFIG ----------------
MODEL_PATH = r"models\hand_landmarker.task"
CAMERA_INDEX = 0
START_HOLD = 0.18
END_HOLD = 0.15
GESTURE_TIMEOUT = 4.0
START_TOL = 65             # tolerant outward starting direction
END_TOL = 70              # tolerant inward ending direction
MIN_ROTATION = 65          # allow imperfect / partial semicircle curves
MIN_PATH_PX = 45           # fingertip movement minimum per hand
MIN_CURVE_RATIO = 1.08     # path length / straight-line distance; gentle curves allowed
DEBUG = True

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def angle_deg(dx, dy):
    return math.degrees(math.atan2(dy, dx))


def angle_diff(a, b):
    return (b - a + 180) % 360 - 180


def xy(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))


def index_angle(hand, w, h):
    base = xy(hand[5], w, h)  # index MCP
    tip = xy(hand[8], w, h)   # index tip
    return angle_deg(tip[0] - base[0], tip[1] - base[1]), tip



def index_only_pose(hand):
    # Wrist-relative distances: index extended, middle/ring/pinky curled.
    wrist = hand[0]
    def d(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)
    index_extended = d(hand[8], wrist) > d(hand[6], wrist) * 1.08
    other_curled = all(d(hand[tip], wrist) < d(hand[pip], wrist) * 1.12
                       for tip, pip in ((12, 10), (16, 14), (20, 18)))
    return index_extended and other_curled


def outward(a_left, a_right):
    # In the mirrored webcam view, outward is left hand ~180°, right hand ~0°.
    return abs(angle_diff(a_left, 180)) <= START_TOL and abs(angle_diff(a_right, 0)) <= START_TOL



def inward(a_left, a_right):
    # Inward is left hand ~0°, right hand ~180°.
    return abs(angle_diff(a_left, 0)) <= END_TOL and abs(angle_diff(a_right, 180)) <= END_TOL



def sort_hands(hands, w, h):
    data = []
    for hand in hands:
        wrist_x = xy(hand[0], w, h)[0]
        ang, tip = index_angle(hand, w, h)
        data.append((wrist_x, hand, ang, tip))
    data.sort(key=lambda x: x[0])
    return data[0], data[1]



def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open webcam")
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.45,
    )

    state = "WAIT_START"
    start_since = None
    end_since = None
    move_started = None
    prev_angles = None
    rotations = [0.0, 0.0]
    paths = [deque(maxlen=120), deque(maxlen=120)]
    path_lengths = [0.0, 0.0]
    last_ts = 0
    message = "Start: index fingers pointing outward"
    done_until = 0

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.monotonic() * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(image, ts)
            hands = result.hand_landmarks or []

            if len(hands) >= 2:
                left, right = sort_hands(hands[:2], w, h)
                la, lt = left[2], left[3]
                ra, rt = right[2], right[3]
                pose_ok = index_only_pose(left[1]) and index_only_pose(right[1])
                curve_ratios = [1.0, 1.0]  # safe debug defaults before tracking starts

                # Draw index-finger trajectories and landmark lines.
                for idx, hand in enumerate((left[1], right[1])):
                    base, tip = xy(hand[5], w, h), xy(hand[8], w, h)
                    cv2.line(frame, base, tip, (0, 255, 255), 3)
                    cv2.circle(frame, tip, 8, (0, 255, 0), -1)
                    if len(paths[idx]) > 1:
                        for j in range(1, len(paths[idx])):
                            cv2.line(frame, paths[idx][j-1], paths[idx][j], (255, 100, 0), 2)

                if state == "WAIT_START":
                    if pose_ok and outward(la, ra):
                        if start_since is None:
                            start_since = time.time()
                        elif time.time() - start_since >= START_HOLD:
                            state = "TRACK_CURVE"
                            move_started = time.time()
                            prev_angles = [la, ra]
                            rotations = [0.0, 0.0]
                            paths = [deque([lt], maxlen=120), deque([rt], maxlen=120)]
                            path_lengths = [0.0, 0.0]
                            start_since = None
                            message = "Draw curves with BOTH index fingers toward each other"
                    else:
                        start_since = None

                elif state == "TRACK_CURVE":
                    if not pose_ok:
                        state = "WAIT_START"
                        prev_angles = None
                        paths = [deque(maxlen=120), deque(maxlen=120)]
                        message = "Index-only pose lost - reset"
                    elif time.time() - move_started > GESTURE_TIMEOUT:
                        state = "WAIT_START"
                        prev_angles = None
                        message = "Timed out - try again"
                    else:
                        # Track rotation direction with wrap-around handling.
                        rotations[0] += angle_diff(prev_angles[0], la)
                        rotations[1] += angle_diff(prev_angles[1], ra)
                        prev_angles = [la, ra]

                        for i, tip in enumerate((lt, rt)):
                            if paths[i]:
                                old = paths[i][-1]
                                path_lengths[i] += math.hypot(tip[0] - old[0], tip[1] - old[1])
                            paths[i].append(tip)

                        # Gentle curve test: path can be curved or somewhat arc-like,
                        # without demanding a mathematically exact semicircle.
                        curve_ratios = []
                        for i in range(2):
                            if len(paths[i]) >= 3:
                                startp, endp = paths[i][0], paths[i][-1]
                                chord = max(1.0, math.hypot(endp[0] - startp[0], endp[1] - startp[1]))
                                curve_ratios.append(path_lengths[i] / chord)
                            else:
                                curve_ratios.append(1.0)

                        rotation_ok = abs(rotations[0]) >= MIN_ROTATION and abs(rotations[1]) >= MIN_ROTATION
                        movement_ok = path_lengths[0] >= MIN_PATH_PX and path_lengths[1] >= MIN_PATH_PX
                        curve_ok = curve_ratios[0] >= MIN_CURVE_RATIO and curve_ratios[1] >= MIN_CURVE_RATIO
                        end_pose = inward(la, ra)

                        # More forgiving: allow either enough rotation OR visible
                        # curved fingertip motion, but still require inward finish.
                        motion_ok = rotation_ok or curve_ok
                        if end_pose and movement_ok and motion_ok:
                            if end_since is None:
                                end_since = time.time()
                            elif time.time() - end_since >= END_HOLD:
                                state = "DONE"
                                message = "COME!"
                                done_until = time.time() + 2.0
                                end_since = None
                        else:
                            end_since = None

                elif state == "DONE":
                    if time.time() >= done_until:
                        state = "WAIT_START"
                        start_since = None
                        end_since = None
                        prev_angles = None
                        paths = [deque(maxlen=120), deque(maxlen=120)]
                        message = "Start: index fingers pointing outward"

                if DEBUG:
                    cv2.putText(frame, f"Angles L/R: {la:.0f}/{ra:.0f}", (10, h-95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                    cv2.putText(frame, f"Rotation L/R: {rotations[0]:.0f}/{rotations[1]:.0f}", (10, h-70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                    cv2.putText(frame, f"Path L/R: {path_lengths[0]:.0f}/{path_lengths[1]:.0f} | Pose:{pose_ok}",
                                (10, h-45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                    cv2.putText(frame, f"Curve ratio L/R: {curve_ratios[0]:.2f}/{curve_ratios[1]:.2f}" if state == "TRACK_CURVE" else "Curve ratio: --",
                                (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
            else:
                if state != "DONE":
                    state = "WAIT_START"
                    start_since = None
                    end_since = None
                    prev_angles = None
                    rotations = [0.0, 0.0]
                    paths = [deque(maxlen=120), deque(maxlen=120)]
                    path_lengths = [0.0, 0.0]
                message = "Show two hands - index fingers only"

            cv2.putText(frame, message, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"State: {state}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)
            cv2.imshow("COME Gesture - Curve Based", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
