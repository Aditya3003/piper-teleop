import math
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, Vector3
from std_msgs.msg import Float64, Bool
from moveit_msgs.srv import GetPositionIK
from builtin_interfaces.msg import Duration
from tf2_ros import Buffer, TransformListener

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINTS = ['joint7', 'joint8']

JOINT_LIMITS = [
    (-2.618, 2.618), (0.0, 3.14), (-2.967, 0.0),
    (-1.745, 1.745), (-1.22, 1.22), (-2.0944, 2.0944),
]
GRIPPER_LIMITS = (0.0, 0.035)

# ===== Poses (joint space) =====
READY_POSE = [0.0, 1.0, -1.2, 0.0, 0.9, 0.0]    # start of control: raised, leaning forward
HOME_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]      # folded rest
PARK_POSE = [0.0, 0.6, -0.9, 0.0, 0.7, 0.0]     # above the table, for holding an object

# ===== Joint motion =====
MAX_JOINT_SPEED = 0.5       # rad/s during control
HOMING_SPEED = 0.3          # rad/s for automatic moves (nobody is controlling)
MAX_GRIPPER_SPEED = 0.03    # m/s
MAX_IK_JUMP = 0.5           # rad
MIN_WRIST_BEND = 0.25       # rad, keep |joint5| above this
RATE_HZ = 50
IK_RATE_HZ = 10

# ===== Cartesian control =====
MAX_CART_SPEED = 0.15            # m/s
WORKSPACE_HALF = (0.15, 0.20, 0.15)   # m: half-size of the box around the ready position (x, y, z)
SOFT_MARGIN = 0.05               # m: slow down within this distance of a wall
VELOCITY_TIMEOUT = 0.3           # s
NO_HANDS_TIMEOUT = 8.0           # s
GRIPPER_OPEN_THRESHOLD = 0.02    # m: above this counts as open (go home), below as closed (park)


def clamp(value, low, high):
    return max(low, min(high, value))


def step_towards(current, target, max_step):
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + max_step * (1 if delta > 0 else -1)


def soft_limit(position, velocity, low, high):
    """Scale a velocity down as the position approaches the wall it is moving towards."""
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
        self.create_subscription(Float64, '/teleop/gripper', self.on_gripper, 10)
        self.create_subscription(Bool, '/teleop/hands_present', self.on_hands, 10)

        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        while not self.ik_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /compute_ik (is move_group running?)')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Joint state
        self.arm = [0.0] * 6
        self.target_arm = list(READY_POSE)
        self.joint_speed = HOMING_SPEED
        self.gripper = 0.0
        self.gripper_target = 0.0

        # Cartesian control
        self.center = None            # ready position: center of the workspace box
        self.target_pos = None        # where link6 should go
        self.last_good_pos = None     # last target the IK could reach
        self.requested_pos = None
        self.orientation = None
        self.ik_pending = False

        # Inputs
        self.velocity = (0.0, 0.0, 0.0)
        self.last_vel_time = None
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

    def on_gripper(self, msg):
        if self.state == 'CONTROL':
            self.gripper_target = clamp(msg.data, *GRIPPER_LIMITS)

    def on_hands(self, msg):
        if msg.data:
            self.last_hands_time = self.now()

    # ---------- 50 Hz: states, Cartesian target, smooth joint motion ----------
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
            self.update_target(dt, now)
            if self.last_hands_time is None or now - self.last_hands_time > NO_HANDS_TIMEOUT:
                if self.gripper > GRIPPER_OPEN_THRESHOLD:
                    self.target_arm = list(HOME_POSE)
                    self.set_state('GO_HOME')
                else:
                    self.target_arm = list(PARK_POSE)
                    self.set_state('GO_PARK')
                self.joint_speed = HOMING_SPEED

        # Smooth, limited joint motion
        targets = [clamp(t, lo, hi) for t, (lo, hi) in zip(self.target_arm, JOINT_LIMITS)]
        self.arm = [step_towards(c, t, self.joint_speed * dt) for c, t in zip(self.arm, targets)]
        self.gripper = step_towards(self.gripper, self.gripper_target, MAX_GRIPPER_SPEED * dt)
        self.publish()

    def update_target(self, dt, now):
        # Velocity from the hand tracker, or zero if it's stale
        if self.last_vel_time is None or now - self.last_vel_time > VELOCITY_TIMEOUT:
            vel = [0.0, 0.0, 0.0]
        else:
            vel = list(self.velocity)

        # Limit the overall speed
        speed = math.sqrt(sum(v * v for v in vel))
        if speed > MAX_CART_SPEED:
            vel = [v * MAX_CART_SPEED / speed for v in vel]

        # Soft workspace box, then move the target
        new_pos = []
        for i in range(3):
            low = self.center[i] - WORKSPACE_HALF[i]
            high = self.center[i] + WORKSPACE_HALF[i]
            v = soft_limit(self.target_pos[i], vel[i], low, high)
            new_pos.append(clamp(self.target_pos[i] + v * dt, low, high))
        self.target_pos = new_pos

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
                self.last_hands_time = self.now()      # grace period before homing
                self.set_state('CONTROL')
            return

        if self.state != 'CONTROL' or self.ik_pending:
            return
        self.request_ik(self.target_pos)

    def read_start_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'link6', Time())
        except Exception as e:
            self.get_logger().warn(f'Waiting for TF base_link -> link6: {e}')
            return False
        p = t.transform.translation
        self.center = (p.x, p.y, p.z)
        self.target_pos = list(self.center)
        self.last_good_pos = list(self.center)
        self.orientation = t.transform.rotation
        self.get_logger().info(f'Ready position: x={p.x:.3f} y={p.y:.3f} z={p.z:.3f}')
        return True

    def request_ik(self, position):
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
        pose.pose.orientation = self.orientation
        req.ik_request.pose_stamped = pose

        self.requested_pos = list(position)
        self.ik_pending = True
        future = self.ik_client.call_async(req)
        future.add_done_callback(self.ik_done)

    def ik_done(self, future):
        self.ik_pending = False
        if self.state != 'CONTROL':
            return            # a late answer after leaving control: ignore it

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

    def reject(self, reason):
        # Pull the target back to the last reachable position, so it can't run away
        self.target_pos = list(self.last_good_pos)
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