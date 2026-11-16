import math
import cv2
import mediapipe as mp
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64, Bool

# ===== Hand roles (MediaPipe's labels, on the mirrored image) =====
MOTION_HAND = 'Right'      # position
WRIST_HAND = 'Left'        # orientation and gripper

# ===== Calibration =====
OPEN_FIST, OPEN_FULL = 0.8, 1.6     # openness: fist -> fully open (both hands)
PINCH_THRESHOLD = 0.35              # thumb tip to fingertip, divided by hand size: below = pinch
GRIPPER_MAX = 0.035                 # m

# ===== Right hand: position =====
GAIN_SIDE = 0.5
GAIN_DEPTH = 1.0
DEADBAND = 0.002

# ===== Left hand: orientation =====
ROT_SPEED = 0.5            # rad/s for up/down/left/right while a pinch is held
ROLL_GAIN = 1.0            # gripper roll per hand roll
ROLL_DEADBAND = 0.01       # rad per frame
DEBOUNCE_FRAMES = 6        # a gesture must be seen this many frames in a row (~0.2 s)

SMOOTHING = 0.3
RATE_HZ = 30

# Finger tip and middle-joint landmarks, and what a pinch with each finger does: (pitch, yaw)
FINGERS = {'index': (8, 6), 'middle': (12, 10), 'ring': (16, 14), 'pinky': (20, 18)}
PINCH_ACTIONS = {
    'index': (ROT_SPEED, 0.0),     # tilt up
    'middle': (-ROT_SPEED, 0.0),   # tilt down
    'ring': (0.0, ROT_SPEED),      # turn left
    'pinky': (0.0, -ROT_SPEED),    # turn right
}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def scale(value, in_min, in_max, out_start, out_end):
    t = (value - in_min) / (in_max - in_min)
    t = max(0.0, min(1.0, t))
    return out_start + t * (out_end - out_start)


def openness_of(lm):
    hand_size = distance(lm[0], lm[9])
    return sum(distance(lm[0], lm[t]) for t in [8, 12, 16, 20]) / 4 / hand_size


def is_extended(lm, tip, pip):
    """A finger is extended if its tip is clearly further from the wrist than its middle joint."""
    return distance(lm[0], lm[tip]) > 1.1 * distance(lm[0], lm[pip])


class HandTracker(Node):

    def __init__(self):
        super().__init__('hand_tracker')
        self.vel_pub = self.create_publisher(Vector3, '/teleop/velocity', 10)
        self.rot_pub = self.create_publisher(Vector3, '/teleop/rotation', 10)
        self.grip_pub = self.create_publisher(Float64, '/teleop/gripper', 10)
        self.present_pub = self.create_publisher(Bool, '/teleop/hands_present', 10)

        self.cap = cv2.VideoCapture(0)
        self.hands = mp_hands.Hands(max_num_hands=2,
                                    min_detection_confidence=0.7,
                                    min_tracking_confidence=0.5)

        # Right hand state
        self.prev = None
        self.smooth = None
        # Left hand state
        self.pinch_candidate = None
        self.pinch_count = 0
        self.active_pinch = None
        self.prev_angle = None
        self.smooth_angle = None
        self.gripper = None

        self.create_timer(1.0 / RATE_HZ, self.update)
        self.get_logger().info('Hand tracker started. Ctrl+C to stop.')

    def update(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('Could not read from webcam', throttle_duration_sec=2.0)
            return

        frame = cv2.flip(frame, 1)
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        motion_lm, wrist_lm = None, None
        if results.multi_hand_landmarks:
            for hand, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                label = handed.classification[0].label
                if label == MOTION_HAND:
                    motion_lm = hand.landmark
                elif label == WRIST_HAND:
                    wrist_lm = hand.landmark

        self.present_pub.publish(Bool(data=motion_lm is not None or wrist_lm is not None))

        velocity, motion_text = self.handle_motion_hand(motion_lm)
        self.vel_pub.publish(velocity)

        rotation, wrist_text = self.handle_wrist_hand(wrist_lm)
        self.rot_pub.publish(rotation)

        cv2.putText(frame, motion_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, wrist_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow('Hand tracker', frame)
        cv2.waitKey(1)

    # ---------- right hand: position ----------
    def handle_motion_hand(self, lm):
        velocity = Vector3()
        if lm is None:
            self.prev = self.smooth = None
            return velocity, 'Right: not visible (stopped)'

        openness = openness_of(lm)
        speed = scale(openness, OPEN_FIST, OPEN_FULL, 0.0, 1.0)

        raw = (lm[9].x, lm[9].y, distance(lm[0], lm[9]))
        if self.smooth is None:
            self.smooth = raw
        else:
            self.smooth = tuple(s + SMOOTHING * (r - s) for s, r in zip(self.smooth, raw))

        if speed == 0.0 or self.prev is None:
            self.prev = self.smooth
            return velocity, f'Right: fist / clutch  (open={openness:.2f})'

        dx, dy, dsize = (c - p for c, p in zip(self.smooth, self.prev))
        self.prev = self.smooth
        if abs(dx) < DEADBAND: dx = 0.0
        if abs(dy) < DEADBAND: dy = 0.0
        if abs(dsize) < DEADBAND: dsize = 0.0

        dt = 1.0 / RATE_HZ
        velocity.x = GAIN_DEPTH * dsize / dt * speed
        velocity.y = -GAIN_SIDE * dx / dt * speed
        velocity.z = -GAIN_SIDE * dy / dt * speed
        return velocity, f'Right: scale {speed * 100:.0f}%  (open={openness:.2f})'

    # ---------- left hand: orientation and gripper ----------
    def handle_wrist_hand(self, lm):
        rotation = Vector3()          # x = pitch rate, y = yaw rate, z = roll rate (rad/s)
        if lm is None:
            self.pinch_candidate, self.pinch_count, self.active_pinch = None, 0, None
            self.prev_angle = self.smooth_angle = None
            return rotation, 'Left: not visible (wrist and gripper hold)'

        hand_size = distance(lm[0], lm[9])

        # Which finger (if any) touches the thumb, while the others stay extended?
        candidate, best = None, PINCH_THRESHOLD
        for name, (tip, pip) in FINGERS.items():
            ratio = distance(lm[4], lm[tip]) / hand_size
            others = [n for n in FINGERS if n != name]
            extended = sum(is_extended(lm, *FINGERS[n]) for n in others)
            if ratio < best and extended >= 2:
                candidate, best = name, ratio

        # Debounce: the gesture must be stable for a few frames
        if candidate == self.pinch_candidate:
            self.pinch_count += 1
        else:
            self.pinch_candidate, self.pinch_count = candidate, 1
        if self.pinch_count >= DEBOUNCE_FRAMES:
            self.active_pinch = candidate

        if self.active_pinch is not None:
            rotation.x, rotation.y = PINCH_ACTIONS[self.active_pinch]
            self.prev_angle = None          # no roll while pinching
            return rotation, f'Left: pinch {self.active_pinch} -> rotating wrist'

        # Roll: change in the knuckle line's angle (index base -> pinky base)
        angle = math.atan2(lm[17].y - lm[5].y, lm[17].x - lm[5].x)
        if self.smooth_angle is None:
            self.smooth_angle = angle
        else:
            diff = math.atan2(math.sin(angle - self.smooth_angle), math.cos(angle - self.smooth_angle))
            self.smooth_angle += SMOOTHING * diff
        if self.prev_angle is not None:
            delta = math.atan2(math.sin(self.smooth_angle - self.prev_angle),
                               math.cos(self.smooth_angle - self.prev_angle))
            if abs(delta) >= ROLL_DEADBAND:
                rotation.z = ROLL_GAIN * delta * RATE_HZ
        self.prev_angle = self.smooth_angle

        # Gripper: fist = closed, open hand = open (only when no pinch is in progress)
        if candidate is None:
            target = scale(openness_of(lm), OPEN_FIST, OPEN_FULL, 0.0, GRIPPER_MAX)
            self.gripper = target if self.gripper is None else self.gripper + SMOOTHING * (target - self.gripper)
            self.grip_pub.publish(Float64(data=self.gripper))

        grip = 0 if self.gripper is None else self.gripper / GRIPPER_MAX * 100
        return rotation, f'Left: gripper {grip:.0f}% open, roll by turning hand'

    def destroy_node(self):
        self.cap.release()
        self.hands.close()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()