# PiPER Gesture Teleoperation

Control an AgileX PiPER 6-DOF robot arm with your hands, using a single webcam.
Built with ROS 2 Jazzy, MoveIt 2, and MediaPipe hand tracking, at roboTUM (Technical University of Munich).

The same nodes drive a virtual twin in RViz and the real arm.

## How it works

**Right hand: the arm**

| Gesture | Robot |
|---|---|
| Moving the hand (left/right, up/down, toward/away from camera) | Gripper moves the same way, relative to its current position |
| Turning the hand like a doorknob | Gripper rolls around its own axis |
| Tilting the palm down | Gripper turns gradually to face down, for picking |
| Fist / open hand | Gripper closes / opens |
| Hand out of view | Arm holds its position |

**Left hand: the base**

| Gesture | Robot |
|---|---|
| Hand edge-on (pinky toward camera) | Arms base rotation, neutral |
| Tilting toward the palm / the back | Whole workspace rotates one way / the other |
| Fist or out of view | No rotation |

With no hands visible for 8 seconds, the arm returns home (gripper open) or parks (gripper closed).

## Architecture

```
webcam -> hand_tracker_v2 -> /teleop/velocity, /teleop/roll, /teleop/down,
                             /teleop/base, /teleop/gripper, /teleop/hands_present
                                   |
                                   v
                          teleop_controller_v2 --/compute_ik--> MoveIt (move_group)
                                   |
                                   v
                             /joint_states
                         /                   \
        robot_state_publisher -> RViz      AgileX driver -> CAN -> real arm
              (virtual twin)
```

The controller turns hand commands into a target pose for the wrist (`link6`), asks MoveIt's
IK for the joint angles, and moves the joints smoothly with joint limits and speed limits.

## Safety features

- Joint limits and a maximum joint and Cartesian speed
- Soft workspace box (slows down near its walls) and a floor height
- IK checks: unreachable poses, large joint jumps (configuration flips), and the wrist singularity make the arm hold instead
- Commands time out, so a crashed or lost tracker stops the arm
- `go_zero` checks the arm's starting angles before moving, ramps slowly, and stops if a joint is blocked

## Requirements

- Ubuntu 24.04, ROS 2 Jazzy, MoveIt 2 (`sudo apt install ros-jazzy-moveit`)
- [AgileX piper_ros](https://github.com/agilexrobotics/piper_ros), branch `humble`, in the same workspace
- Python: `mediapipe==0.10.14`, `opencv-python`, `piper_sdk`, `python-can`, NumPy < 2, SciPy (`python3-scipy`)
- A webcam

**Jazzy fix for AgileX's MoveIt configuration:** MoveIt on Jazzy requires acceleration limits.
In `piper_ros/src/piper_moveit/piper_with_gripper_moveit/config/joint_limits.yaml`, set for every joint:

```yaml
    has_acceleration_limits: true
    max_acceleration: 1.0
```

## Setup

```bash
mkdir -p ~/piper_ws/src && cd ~/piper_ws/src
git clone -b humble https://github.com/agilexrobotics/piper_ros.git
git clone https://github.com/Aditya3003/piper-teleop.git piper_teleop
cd ~/piper_ws
colcon build --symlink-install
source install/setup.bash
```

## Running

**Virtual twin only (no robot):**

```bash
ros2 launch piper_teleop teleop.launch.py
```

**Real arm** (after activating CAN with `bash can_activate.sh can0 1000000` from piper_ros):

```bash
ros2 launch piper_teleop robot.launch.py
```

This first moves the arm slowly to its zero pose (`go_zero`), and only starts the driver
and teleoperation if that succeeds. Keep the area clear and the power switch within reach.

## Known limitations

- Depth (toward/away from the camera) is estimated from the apparent hand size, so it is less precise than the other directions. A depth camera would improve it.
- Fully stretching the arm can make the IK fail until the arm is moved slightly sideways.
- Small stop-and-go jitter from the 10 Hz IK rate; base rotation also uses an unsmoothed hand signal.

## Credits

- [AgileX Robotics piper_ros](https://github.com/agilexrobotics/piper_ros): robot model, MoveIt configuration, and driver (not included here)
- [MoveIt 2](https://moveit.ai), [MediaPipe](https://developers.google.com/mediapipe)

Author: Sai Krishna Aditya Kambhampati, roboTUM