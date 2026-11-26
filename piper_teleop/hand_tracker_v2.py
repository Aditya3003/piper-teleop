import math
import cv2
import mediapipe as mp
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64, Bool

# ===== Hand roles (MediaPipe's labels, on the mirrored image) =====
ARM_HAND = 'Right'     # movement, doorknob, palm down, gripper
BASE_HAND = 'Left'     # base rotation

# ===== Right hand =====
GAIN_SIDE = 1.0        # m of robot motion per full image width of hand motion
GAIN_DEPTH = 1.5       # m per unit change in hand width (toward/away from camera)
DEADBAND = 0.002       # ignore tiny hand jitter (image units per frame)
ROLL_GAIN = 1.0        # gripper roll per hand roll; set -1.0 if it rolls the wrong way
ROLL_DEADBAND = 0.01   # rad per frame
BEND_NORMAL = 1.8      # bend above this: gripper in normal orientation
BEND_DOWN = 0.2        # bend below this: gripper fully facing down
GRIPPER_MAX = 0.035    # m, fully open

# ===== Left hand (palm_side, sign-corrected to match your right-hand numbers) =====
EDGE = -0.10           # edge-on value
NEUTRAL = 0.08         # half-width of the neutral zone around EDGE
FULL_BACK = -0.40      # full speed toward the back
FULL_PALM = 0.30       # full speed toward the palm

SMOOTHING = 0.3        # 0..1, lower = smoother
RATE_HZ = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ---------- measurements ----------
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def scale(value, in_a, in_b, out_a, out_b):
    """Map value from [in_a, in_b] to [out_a, out_b], clamped. Works in either direction."""
    t = (value - in_a) / (in_b - in_a)
    t = max(0.0, min(1.0, t))
    return out_a + t * (out_b - out_a)


def wrap(angle):
    """Keep an angle difference between -pi and pi."""
    return math.atan2(math.sin(angle), math.cos(angle))


def extended_fingers(lm):
    """How many of the four fingers are stretched out (tip clearly further from the wrist than its middle joint)."""
    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]
    return sum(dist(lm[0], lm[tip]) > 1.1 * dist(lm[0], lm[pip]) for tip, pip in fingers)


def palm_side_of(lm):
    """Triangle wrist / index base / pinky base: + palm facing, ~0 edge-on, - back of hand (right hand)."""
    cross = ((lm[5].x - lm[0].x) * (lm[17].y - lm[0].y)
             - (lm[5].y - lm[0].y) * (lm[17].x - lm[0].x))
    return cross / dist(lm[0], lm[9]) ** 2


def bend_of(lm):
    """Hand length vs width: + upright, ~0 palm flat facing down, - fingers below the wrist."""
    length = dist(lm[0], lm[9]) / dist(lm[5], lm[17])
    return length if lm[9].y < lm[0].y else -length


class HandTrackerV2(Node):

    def __init__(self):
        super().__init__('hand_tracker_v2')
        self.vel_pub = self.create_publisher(Vector3, '/teleop/velocity', 10)
        self.grip_pub = self.create_publisher(Float64, '/teleop/gripper', 10)
        self.roll_pub = self.create_publisher(Float64, '/teleop/roll', 10)      # rad/s, joint6
        self.down_pub = self.create_publisher(Float64, '/teleop/down', 10)      # 0 = normal, 1 = facing down
        self.base_pub = self.create_publisher(Float64, '/teleop/base', 10)      # -1..1, base rotation speed
        self.present_pub = self.create_publisher(Bool, '/teleop/hands_present', 10)

        self.cap = cv2.VideoCapture(0)
        self.hands = mp_hands.Hands(max_num_hands=2,
                                    min_detection_confidence=0.7,
                                    min_tracking_confidence=0.5)

        # Right hand state
        self.smooth_pos = None     # smoothed (x, y, width)
        self.prev_pos = None
        self.smooth_angle = None
        self.prev_angle = None
        self.closed = None         # gripper closed? (None until first seen)
        self.down = 0.0
        # Left hand state
        self.armed = False

        self.create_timer(1.0 / RATE_HZ, self.update)
        self.get_logger().info('Hand tracker v2 started. Ctrl+C to stop.')

    def update(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('Could not read from webcam', throttle_duration_sec=2.0)
            return

        frame = cv2.flip(frame, 1)
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        arm_lm, base_lm = None, None
        if results.multi_hand_landmarks:
            for hand, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                label = handed.classification[0].label
                if label == ARM_HAND:
                    arm_lm = hand.landmark
                elif label == BASE_HAND:
                    base_lm = hand.landmark

        self.present_pub.publish(Bool(data=arm_lm is not None or base_lm is not None))

        texts = self.handle_arm_hand(arm_lm) + self.handle_base_hand(base_lm)
        for i, text in enumerate(texts):
            cv2.putText(frame, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow('Hand tracker v2', frame)
        cv2.waitKey(1)

    # ---------- right hand: arm ----------
    def handle_arm_hand(self, lm):
        if lm is None:
            # Hand lost: stop moving and rolling; gripper and down-blend keep their last values
            self.smooth_pos = self.prev_pos = None
            self.smooth_angle = self.prev_angle = None
            self.vel_pub.publish(Vector3())
            self.roll_pub.publish(Float64(data=0.0))
            return ['Right: not visible (arm holds)']

        # --- Position: wrist (landmark 0) and hand width, both unaffected by fist or palm tilt
        raw = (lm[0].x, lm[0].y, dist(lm[5], lm[17]))
        if self.smooth_pos is None:
            self.smooth_pos = raw
        else:
            self.smooth_pos = tuple(s + SMOOTHING * (r - s) for s, r in zip(self.smooth_pos, raw))

        velocity = Vector3()
        if self.prev_pos is not None:
            dx, dy, dw = (c - p for c, p in zip(self.smooth_pos, self.prev_pos))
            if abs(dx) < DEADBAND: dx = 0.0
            if abs(dy) < DEADBAND: dy = 0.0
            if abs(dw) < DEADBAND: dw = 0.0
            dt = 1.0 / RATE_HZ
            velocity.x = GAIN_DEPTH * dw / dt     # hand closer (wider) -> forward
            velocity.y = -GAIN_SIDE * dx / dt     # hand right -> robot's right (-y)
            velocity.z = -GAIN_SIDE * dy / dt     # hand up -> up
        self.prev_pos = self.smooth_pos
        self.vel_pub.publish(velocity)

        # --- Gripper: fist closes, open hand opens, in between keeps the last state (hysteresis)
        n = extended_fingers(lm)
        if n >= 3:
            self.closed = False
        elif n <= 1:
            self.closed = True
        if self.closed is not None:
            self.grip_pub.publish(Float64(data=0.0 if self.closed else GRIPPER_MAX))

        # --- Doorknob: change of the knuckle-line angle -> roll speed
        angle = math.atan2(lm[17].y - lm[5].y, lm[17].x - lm[5].x)
        if self.smooth_angle is None:
            self.smooth_angle = angle
        else:
            self.smooth_angle += SMOOTHING * wrap(angle - self.smooth_angle)
        roll = 0.0
        if self.prev_angle is not None:
            delta = wrap(self.smooth_angle - self.prev_angle)
            if abs(delta) >= ROLL_DEADBAND:
                roll = ROLL_GAIN * delta * RATE_HZ
        self.prev_angle = self.smooth_angle
        self.roll_pub.publish(Float64(data=roll))

        # --- Palm down: bend -> 0 (normal) .. 1 (facing down)
        bend = bend_of(lm)
        target = scale(bend, BEND_NORMAL, BEND_DOWN, 0.0, 1.0)
        self.down += SMOOTHING * (target - self.down)
        self.down_pub.publish(Float64(data=self.down))

        grip = 'CLOSED' if self.closed else 'open'
        return [f'Right: gripper {grip}  ({n} fingers)',
                f'       down {self.down * 100:.0f}%  (bend={bend:.2f})']

    # ---------- left hand: base ----------
    def handle_base_hand(self, lm):
        if lm is None:
            self.armed = False
            self.base_pub.publish(Float64(data=0.0))
            return ['Left: not visible (no rotation)']

        palm_side = -palm_side_of(lm)    # left hand is mirrored: flip the sign

        # Arm at edge-on, disarm with a fist
        if extended_fingers(lm) <= 1:
            self.armed = False
        elif not self.armed and abs(palm_side - EDGE) < NEUTRAL:
            self.armed = True

        rate = 0.0
        if self.armed:
            if palm_side < EDGE - NEUTRAL:
                rate = -scale(palm_side, EDGE - NEUTRAL, FULL_BACK, 0.0, 1.0)
            elif palm_side > EDGE + NEUTRAL:
                rate = scale(palm_side, EDGE + NEUTRAL, FULL_PALM, 0.0, 1.0)
        self.base_pub.publish(Float64(data=rate))

        state = 'ARMED' if self.armed else 'disarmed (go edge-on)'
        return [f'Left: {state}  rate {rate:+.2f}  (palm_side={palm_side:.2f})']

    def destroy_node(self):
        self.cap.release()
        self.hands.close()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandTrackerV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()