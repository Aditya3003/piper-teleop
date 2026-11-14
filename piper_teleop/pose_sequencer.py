import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINTS = ['joint7', 'joint8']   # two fingers; joint8 mirrors joint7

# Joint limits from AgileX's URDF (rad); the gripper in metres
JOINT_LIMITS = [
    (-2.618, 2.618),    # joint1: base rotation
    (0.0, 3.14),        # joint2: shoulder, only positive
    (-2.967, 0.0),      # joint3: elbow, only negative
    (-1.745, 1.745),    # joint4: wrist
    (-1.22, 1.22),      # joint5: wrist
    (-2.0944, 2.0944),  # joint6: wrist rotation
]
GRIPPER_LIMITS = (0.0, 0.035)

# Poses: six arm angles (rad) and the gripper opening (m)
POSES = [
    ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0),     # rest
    ([0.5, 0.8, -0.8, 0.0, 0.5, 0.0], 0.03),   # turn and lean forward, gripper open
    ([0.5, 0.8, -0.8, 0.0, 0.5, 0.0], 0.0),    # close gripper
    ([-0.5, 0.6, -0.6, 0.0, 0.4, 0.5], 0.0),   # turn to the other side, rotate wrist
    ([-0.5, 0.6, -0.6, 0.0, 0.4, 0.5], 0.03),  # open gripper
]

MAX_JOINT_SPEED = 0.5      # rad/s: no arm joint ever moves faster than this
MAX_GRIPPER_SPEED = 0.02   # m/s
RATE_HZ = 50
HOLD_TIME = 1.0            # seconds to pause at each pose


def clamp(value, low, high):
    return max(low, min(high, value))


def step_towards(current, target, max_step):
    """Move current towards target by at most max_step."""
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + max_step * (1 if delta > 0 else -1)


class PoseSequencer(Node):

    def __init__(self):
        super().__init__('pose_sequencer')
        self.publisher_ = self.create_publisher(JointState, '/joint_states', 10)

        self.arm = [0.0] * 6      # where we currently command the arm to be
        self.gripper = 0.0
        self.pose_index = 0
        self.hold_until = None

        self.timer = self.create_timer(1.0 / RATE_HZ, self.update)
        self.get_logger().info('Pose sequencer started.')

    def update(self):
        target_arm, target_gripper = POSES[self.pose_index]

        # Safety layer 1: targets can never leave the joint limits
        target_arm = [clamp(t, lo, hi) for t, (lo, hi) in zip(target_arm, JOINT_LIMITS)]
        target_gripper = clamp(target_gripper, *GRIPPER_LIMITS)

        # Safety layer 2: each joint moves at most a small step per cycle (speed limit)
        dt = 1.0 / RATE_HZ
        self.arm = [step_towards(c, t, MAX_JOINT_SPEED * dt) for c, t in zip(self.arm, target_arm)]
        self.gripper = step_towards(self.gripper, target_gripper, MAX_GRIPPER_SPEED * dt)

        self.publish()

        # Target reached? Hold, then go to the next pose
        reached = self.arm == target_arm and self.gripper == target_gripper
        now = self.get_clock().now().nanoseconds / 1e9
        if reached:
            if self.hold_until is None:
                self.hold_until = now + HOLD_TIME
            elif now >= self.hold_until:
                self.pose_index = (self.pose_index + 1) % len(POSES)
                self.hold_until = None
                self.get_logger().info(f'Moving to pose {self.pose_index}')

    def publish(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ARM_JOINTS + GRIPPER_JOINTS
        msg.position = self.arm + [self.gripper, -self.gripper]
        self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PoseSequencer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()