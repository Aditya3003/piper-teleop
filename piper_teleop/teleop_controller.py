import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, Vector3
from std_msgs.msg import Float64, Bool
from moveit_msgs.srv import GetPositionIK
from builtin_interfaces.msg import Duration
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINTS = ['joint7', 'joint8']

JOINT_LIMITS = [
    (-2.618, 2.618), (0.0, 3.14), (-2.967, 0.0),
    (-1.745, 1.745), (-1.22, 1.22), (-2.0944, 2.0944),
]
GRIPPER_LIMITS = (0.0, 0.035)

# ===== Poses (joint space) =====
READY_POSE = [0.0, 1.0, -1.2, 0.0, 0.9, 0.0]
HOME_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
PARK_POSE = [0.0, 0.6, -0.9, 0.0, 0.7, 0.0]

# ===== Joint motion =====
MAX_JOINT_SPEED = 0.5
HOMING_SPEED = 0.3
MAX_GRIPPER_SPEED = 0.03
MAX_IK_JUMP = 0.5
MIN_WRIST_BEND = 0.25
RATE_HZ = 50
IK_RATE_HZ = 10

# ===== Cartesian control =====
MAX_CART_SPEED = 0.15                  # m/s
MAX_ROT_SPEED = 0.8                    # rad/s, for each rotation command
WORKSPACE_HALF = (0.15, 0.20, 0.30)
Z_FLOOR = 0.18                         # m: lowest link6 height (13.6 cm gripper + margin)
SOFT_MARGIN = 0.05
COMMAND_TIMEOUT = 0.3                  # s: stale velocity/rotation commands count as zero
NO_HANDS_TIMEOUT = 8.0
GRIPPER_OPEN_THRESHOLD = 0.02


def clamp(value, low, high):
    return max(low, min(high, value))


def step_towards(current, target, max_step):
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + max_step * (1 if delta > 0 else -1)


def soft_limit(position, velocity, low, high):
    if velocity > 0:
        room = high - position
    elif velocity < 0:
        room = position - low
    else:
        return 0.0
    return velocity * clamp(room / SOFT_MARGIN, 0.0, 1.0)


class TeleopController(Node):

    def __init__(self):
        super().__init__('teleop_controller')
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.create_subscription(Vector3, '/teleop/velocity', self.on_velocity, 10)
        self.create_subscription(Vector3, '/teleop/rotation', self.on_rotation, 10)
        self.create_subscription(Float64, '/teleop/gripper', self.on_gripper, 10)
        self.create_subscription(Bool, '/teleop/hands_present', self.on_hands, 10)

        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        while not self.ik_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /compute_ik (is move_group running?)')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Joints
        self.arm = [0.0] * 6
        self.target_arm = list(READY_POSE)
        self.joint_speed = HOMING_SPEED
        self.gripper = 0.0
        self.gripper_target = 0.0

        # Cartesian target: position and orientation of link6
        self.center = None
        self.target_pos = None
        self.target_q = None
        self.last_good_pos = None
        self.last_good_q = None
        self.requested_pos = None
        self.requested_q = None
        self.ik_pending = False

        # Inputs
        self.velocity = (0.0, 0.0, 0.0)
        self.last_vel_time = None
        self.rotation = (0.0, 0.0, 0.0)     # pitch, yaw, roll rates
        self.last_rot_time = None
        self.last_hands_time = None

        self.state = 'GO_READY'
        self.settle_until = None

        self.create_timer(1.0 / RATE_HZ, self.motion_update)
        self.create_timer(1.0 / IK_RATE_HZ, self.ik_update)
        self.get_logger().info('Teleop controller started: moving to the ready pose.')

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def set_state(self, state):
        self.state = state
        self.get_logger().info(f'State: {state}')

    # ---------- inputs ----------
    def on_velocity(self, msg):
        self.velocity = (msg.x, msg.y, msg.z)
        self.last_vel_time = self.now()

    def on_rotation(self, msg):
        self.rotation = (msg.x, msg.y, msg.z)
        self.last_rot_time = self.now()

    def on_gripper(self, msg):
        if self.state == 'CONTROL':
            self.gripper_target = clamp(msg.data, *GRIPPER_LIMITS)

    def on_hands(self, msg):
        if msg.data:
            self.last_hands_time = self.now()

    def fresh(self, stamp, now):
        return stamp is not None and now - stamp <= COMMAND_TIMEOUT

    # ---------- 50 Hz ----------
    def motion_update(self):
        dt = 1.0 / RATE_HZ
        now = self.now()
        targets = [clamp(t, lo, hi) for t, (lo, hi) in zip(self.target_arm, JOINT_LIMITS)]
        reached = self.arm == targets

        if self.state == 'GO_READY' and reached:
            self.set_state('SETTLE')
            self.settle_until = now + 1.0

        elif self.state in ('GO_HOME', 'GO_PARK') and reached:
            self.set_state('RESTING')

        elif self.state == 'RESTING':
            if self.last_hands_time is not None and now - self.last_hands_time < 0.5:
                self.target_arm = list(READY_POSE)
                self.joint_speed = HOMING_SPEED
                self.set_state('GO_READY')

        elif self.state == 'CONTROL':
            self.update_position(dt, now)
            self.update_orientation(dt, now)
            if self.last_hands_time is None or now - self.last_hands_time > NO_HANDS_TIMEOUT:
                if self.gripper > GRIPPER_OPEN_THRESHOLD:
                    self.target_arm = list(HOME_POSE)
                    self.set_state('GO_HOME')
                else:
                    self.target_arm = list(PARK_POSE)
                    self.set_state('GO_PARK')
                self.joint_speed = HOMING_SPEED

        targets = [clamp(t, lo, hi) for t, (lo, hi) in zip(self.target_arm, JOINT_LIMITS)]
        self.arm = [step_towards(c, t, self.joint_speed * dt) for c, t in zip(self.arm, targets)]
        self.gripper = step_towards(self.gripper, self.gripper_target, MAX_GRIPPER_SPEED * dt)
        self.publish()

    def update_position(self, dt, now):
        vel = list(self.velocity) if self.fresh(self.last_vel_time, now) else [0.0, 0.0, 0.0]
        speed = math.sqrt(sum(v * v for v in vel))
        if speed > MAX_CART_SPEED:
            vel = [v * MAX_CART_SPEED / speed for v in vel]

        new_pos = []
        for i in range(3):
            low = self.center[i] - WORKSPACE_HALF[i]
            high = self.center[i] + WORKSPACE_HALF[i]
            if i == 2:
                low = max(low, Z_FLOOR)
            v = soft_limit(self.target_pos[i], vel[i], low, high)
            new_pos.append(clamp(self.target_pos[i] + v * dt, low, high))
        self.target_pos = new_pos

    def update_orientation(self, dt, now):
        if not self.fresh(self.last_rot_time, now):
            return
        pitch, yaw, roll = (clamp(r, -MAX_ROT_SPEED, MAX_ROT_SPEED) for r in self.rotation)
        q = self.target_q

        # Left/right: around the room's vertical axis
        if yaw != 0.0:
            q = Rotation.from_rotvec([0.0, 0.0, yaw * dt]) * q

        # Up/down: around the horizontal axis across the gripper's pointing direction
        if pitch != 0.0:
            pointing = q.apply([0.0, 0.0, 1.0])
            axis = np.cross(pointing, [0.0, 0.0, 1.0])
            norm = np.linalg.norm(axis)
            axis = q.apply([1.0, 0.0, 0.0]) if norm < 1e-3 else axis / norm   # pointing straight up/down
            q = Rotation.from_rotvec(axis * pitch * dt) * q

        # Roll: around the gripper's own axis
        if roll != 0.0:
            q = q * Rotation.from_rotvec([0.0, 0.0, roll * dt])

        self.target_q = q

    def publish(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ARM_JOINTS + GRIPPER_JOINTS
        msg.position = self.arm + [self.gripper, -self.gripper]
        self.joint_pub.publish(msg)

    # ---------- 10 Hz: IK ----------
    def ik_update(self):
        if self.state == 'SETTLE' and self.now() >= self.settle_until:
            if self.read_start_pose():
                self.joint_speed = MAX_JOINT_SPEED
                self.last_hands_time = self.now()
                self.set_state('CONTROL')
            return

        if self.state != 'CONTROL' or self.ik_pending:
            return
        self.request_ik(self.target_pos, self.target_q)

    def read_start_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'link6', Time())
        except Exception as e:
            self.get_logger().warn(f'Waiting for TF base_link -> link6: {e}')
            return False
        p = t.transform.translation
        r = t.transform.rotation
        self.center = (p.x, p.y, p.z)
        self.target_pos = list(self.center)
        self.last_good_pos = list(self.center)
        self.target_q = Rotation.from_quat([r.x, r.y, r.z, r.w])
        self.last_good_q = self.target_q
        self.get_logger().info(f'Ready position: x={p.x:.3f} y={p.y:.3f} z={p.z:.3f}')
        return True

    def request_ik(self, position, orientation):
        req = GetPositionIK.Request()
        req.ik_request.group_name = 'arm'
        req.ik_request.ik_link_name = 'link6'
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = Duration(sec=0, nanosec=50_000_000)

        seed = JointState()
        seed.name = ARM_JOINTS + GRIPPER_JOINTS
        seed.position = self.arm + [self.gripper, -self.gripper]
        req.ik_request.robot_state.joint_state = seed

        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
        qx, qy, qz, qw = orientation.as_quat()
        pose.pose.orientation.x, pose.pose.orientation.y = qx, qy
        pose.pose.orientation.z, pose.pose.orientation.w = qz, qw
        req.ik_request.pose_stamped = pose

        self.requested_pos = list(position)
        self.requested_q = orientation
        self.ik_pending = True
        future = self.ik_client.call_async(req)
        future.add_done_callback(self.ik_done)

    def ik_done(self, future):
        self.ik_pending = False
        if self.state != 'CONTROL':
            return

        result = future.result()
        if result is None or result.error_code.val != 1:
            self.reject('No IK solution')
            return

        solution = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position))
        new_target = [solution[j] for j in ARM_JOINTS]

        jump = max(abs(n - c) for n, c in zip(new_target, self.arm))
        if jump > MAX_IK_JUMP:
            self.reject(f'IK jump of {jump:.2f} rad')
            return
        if abs(new_target[4]) < MIN_WRIST_BEND:
            self.reject('Too close to the wrist singularity')
            return

        self.target_arm = new_target
        self.last_good_pos = self.requested_pos
        self.last_good_q = self.requested_q

    def reject(self, reason):
        # Pull position and orientation back to the last reachable pose
        self.target_pos = list(self.last_good_pos)
        self.target_q = self.last_good_q
        self.get_logger().warn(f'{reason}: holding', throttle_duration_sec=1.0)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()