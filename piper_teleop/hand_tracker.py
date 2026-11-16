import math
import cv2
import mediapipe as mp
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64, Bool

# ===== Hand roles (MediaPipe's labels, on the mirrored image) =====
MOTION_HAND = 'Right'     # swap these two if the roles come out reversed
GRIPPER_HAND = 'Left'

# ===== Calibration (check the values shown in the camera window) =====
OPEN_FIST, OPEN_FULL = 0.83, 1.75          # motion hand openness: fist -> fully open
PINCH_CLOSED, PINCH_OPEN = 0.25, 0.8     # gripper hand: thumb-index distance / hand size
GRIPPER_MAX = 0.035                       # m, fully open

# ===== Motion scaling =====
GAIN_SIDE = 0.5        # m of robot motion per full image width of hand motion
GAIN_DEPTH = 1.0       # m of robot motion per unit change in hand size
SMOOTHING = 0.3        # 0..1, lower = smoother
DEADBAND = 0.002       # ignore tiny hand jitter (image units per frame)
RATE_HZ = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def scale(value, in_min, in_max, out_start, out_end):
    t = (value - in_min) / (in_max - in_min)
    t = max(0.0, min(1.0, t))
    return out_start + t * (out_end - out_start)


class HandTracker(Node):

    def __init__(self):
        super().__init__('hand_tracker')
        self.vel_pub = self.create_publisher(Vector3, '/teleop/velocity', 10)
        self.grip_pub = self.create_publisher(Float64, '/teleop/gripper', 10)
        self.present_pub = self.create_publisher(Bool, '/teleop/hands_present', 10)

        self.cap = cv2.VideoCapture(0)
        self.hands = mp_hands.Hands(max_num_hands=2,
                                    min_detection_confidence=0.7,
                                    min_tracking_confidence=0.5)

        self.prev = None          # previous smoothed (x, y, size) of the motion hand
        self.smooth = None        # current smoothed (x, y, size)
        self.gripper = None       # smoothed gripper value

        self.create_timer(1.0 / RATE_HZ, self.update)
        self.get_logger().info('Hand tracker started. Ctrl+C to stop.')

    def update(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('Could not read from webcam', throttle_duration_sec=2.0)
            return

        frame = cv2.flip(frame, 1)
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        motion_lm, gripper_lm = None, None
        if results.multi_hand_landmarks:
            for hand, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                label = handed.classification[0].label
                if label == MOTION_HAND:
                    motion_lm = hand.landmark
                elif label == GRIPPER_HAND:
                    gripper_lm = hand.landmark

        self.present_pub.publish(Bool(data=motion_lm is not None or gripper_lm is not None))

        velocity, speed_text = self.handle_motion_hand(motion_lm)
        self.vel_pub.publish(velocity)
        grip_text = self.handle_gripper_hand(gripper_lm)

        cv2.putText(frame, speed_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, grip_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Hand tracker', frame)
        cv2.waitKey(1)

    def handle_motion_hand(self, lm):
        velocity = Vector3()     # zero unless the motion hand says otherwise
        if lm is None:
            self.prev = self.smooth = None      # hand lost: reset, so nothing jumps later
            return velocity, 'Motion hand: not visible (stopped)'

        hand_size = distance(lm[0], lm[9])
        openness = sum(distance(lm[0], lm[t]) for t in [8, 12, 16, 20]) / 4 / hand_size
        speed = scale(openness, OPEN_FIST, OPEN_FULL, 0.0, 1.0)

        raw = (lm[9].x, lm[9].y, hand_size)
        if self.smooth is None:
            self.smooth = raw
        else:
            self.smooth = tuple(s + SMOOTHING * (r - s) for s, r in zip(self.smooth, raw))

        if speed == 0.0 or self.prev is None:
            self.prev = self.smooth             # fist (clutch) or just appeared: no motion
            return velocity, f'Motion hand: fist / clutch  (open={openness:.2f})'

        dx, dy, dsize = (c - p for c, p in zip(self.smooth, self.prev))
        self.prev = self.smooth
        if abs(dx) < DEADBAND: dx = 0.0
        if abs(dy) < DEADBAND: dy = 0.0
        if abs(dsize) < DEADBAND: dsize = 0.0

        dt = 1.0 / RATE_HZ
        velocity.x = GAIN_DEPTH * dsize / dt * speed    # hand closer to camera -> forward
        velocity.y = -GAIN_SIDE * dx / dt * speed       # hand right -> robot's right (-y)
        velocity.z = -GAIN_SIDE * dy / dt * speed       # hand up (image y decreases) -> up
        return velocity, f'Motion hand: speed {speed * 100:.0f}%  (open={openness:.2f})'

    def handle_gripper_hand(self, lm):
        if lm is None:
            return 'Gripper hand: not visible (gripper holds)'   # publish nothing: keep state

        hand_size = distance(lm[0], lm[9])
        pinch = distance(lm[4], lm[8]) / hand_size
        target = scale(pinch, PINCH_CLOSED, PINCH_OPEN, 0.0, GRIPPER_MAX)
        self.gripper = target if self.gripper is None else self.gripper + SMOOTHING * (target - self.gripper)

        self.grip_pub.publish(Float64(data=self.gripper))
        return f'Gripper: {self.gripper / GRIPPER_MAX * 100:.0f}% open  (pinch={pinch:.2f})'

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