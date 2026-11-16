import math
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from builtin_interfaces.msg import Duration
from tf2_ros import Buffer, TransformListener

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINTS = ['joint7', 'joint8']

MIN_WRIST_BEND = 0.25

JOINT_LIMITS = [
    (-2.618, 2.618), (0.0, 3.14), (-2.967, 0.0),
    (-1.745, 1.745), (-1.22, 1.22), (-2.0944, 2.0944),
]

READY_POSE = [0.0, 1.0, -1.2, 0.0, 0.9, 0.0]   # arm raised, leaning forward

MAX_JOINT_SPEED = 0.5    # rad/s
MAX_IK_JUMP = 0.5        # rad: reject IK solutions that move any joint more than this at once
RATE_HZ = 50             # joint motion and publishing
IK_RATE_HZ = 10          # IK requests per second

CIRCLE_RADIUS = 0.05     # m
CIRCLE_PERIOD = 10.0     # s per full circle


def clamp(value, low, high):
    return max(low, min(high, value))


def step_towards(current, target, max_step):
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + max_step * (1 if delta > 0 else -1)


class IKFollower(Node):

    def __init__(self):
        super().__init__('ik_follower')
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)

        # MoveIt's IK service
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        while not self.ik_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /compute_ik (is move_group running?)')

        # TF, to read link6's pose once the ready pose is reached
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.arm = [0.0] * 6               # currently commanded joint angles
        self.target_arm = list(READY_POSE) # where the joints are heading
        self.gripper = 0.0

        self.state = 'GO_READY'            # GO_READY -> SETTLE -> FOLLOW
        self.settle_until = None
        self.circle_center = None          # link6 position at the ready pose
        self.orientation = None            # link6 orientation, kept constant
        self.follow_start = None
        self.ik_pending = False

        self.create_timer(1.0 / RATE_HZ, self.motion_update)
        self.create_timer(1.0 / IK_RATE_HZ, self.ik_update)
        self.get_logger().info('IK follower started: moving to the ready pose.')

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    # ---------- 50 Hz: smooth, limited joint motion ----------
    def motion_update(self):
        dt = 1.0 / RATE_HZ
        targets = [clamp(t, lo, hi) for t, (lo, hi) in zip(self.target_arm, JOINT_LIMITS)]
        self.arm = [step_towards(c, t, MAX_JOINT_SPEED * dt) for c, t in zip(self.arm, targets)]

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ARM_JOINTS + GRIPPER_JOINTS
        msg.position = self.arm + [self.gripper, -self.gripper]
        self.joint_pub.publish(msg)

        # Ready pose reached: wait a moment so TF is up to date
        if self.state == 'GO_READY' and self.arm == targets:
            self.state = 'SETTLE'
            self.settle_until = self.now() + 1.0

    # ---------- 10 Hz: new target, ask MoveIt for the joint angles ----------
    def ik_update(self):
        if self.state == 'SETTLE' and self.now() >= self.settle_until:
            if self.read_start_pose():
                self.state = 'FOLLOW'
                self.follow_start = self.now()
                self.get_logger().info('Following a circle with IK.')
            return

        if self.state != 'FOLLOW' or self.ik_pending:
            return

        # Target: a circle in the y-z plane around the start position
        angle = 2 * math.pi * (self.now() - self.follow_start) / CIRCLE_PERIOD
        cx, cy, cz = self.circle_center
        target = (cx, cy + CIRCLE_RADIUS * math.sin(angle), cz + CIRCLE_RADIUS * (math.cos(angle) - 1))

        self.request_ik(target)

    def read_start_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'link6', Time())
        except Exception as e:
            self.get_logger().warn(f'Waiting for TF base_link -> link6: {e}')
            return False
        p = t.transform.translation
        self.circle_center = (p.x, p.y, p.z)
        self.orientation = t.transform.rotation
        self.get_logger().info(f'Start position: x={p.x:.3f} y={p.y:.3f} z={p.z:.3f}')
        return True

    def request_ik(self, position):
        req = GetPositionIK.Request()
        req.ik_request.group_name = 'arm'
        req.ik_request.ik_link_name = 'link6'
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = Duration(sec=0, nanosec=50_000_000)  # 50 ms

        # Seed: the current angles, so MoveIt finds the nearest solution
        seed = JointState()
        seed.name = ARM_JOINTS + GRIPPER_JOINTS
        seed.position = self.arm + [self.gripper, -self.gripper]
        req.ik_request.robot_state.joint_state = seed

        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
        pose.pose.orientation = self.orientation
        req.ik_request.pose_stamped = pose

        self.ik_pending = True
        future = self.ik_client.call_async(req)
        future.add_done_callback(self.ik_done)

    def ik_done(self, future):
        self.ik_pending = False
        result = future.result()
        if result is None or result.error_code.val != 1:
            self.get_logger().warn(
                f'No IK solution: holding. Joints: {[round(a, 2) for a in self.arm]}',
                throttle_duration_sec=1.0)
            return
        solution = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
        new_target = [solution[j] for j in ARM_JOINTS]

        # Keep away from the wrist singularity (joint5 near 0)
        if abs(new_target[4]) < MIN_WRIST_BEND:
            self.get_logger().warn(
                f'Too close to the wrist singularity: holding. Joints: {[round(a, 2) for a in self.arm]}',
                throttle_duration_sec=1.0)
            return

        # Reject big jumps (a sign of a different arm configuration, e.g. a wrist flip)
        jump = max(abs(n - c) for n, c in zip(new_target, self.arm))
        if jump > MAX_IK_JUMP:
            self.get_logger().warn(
                f'IK jump of {jump:.2f} rad rejected. Joints: {[round(a, 2) for a in self.arm]}',
                throttle_duration_sec=1.0)
            return

        self.target_arm = new_target


def main(args=None):
    rclpy.init(args=args)
    node = IKFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()