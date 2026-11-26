import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    teleop_share = get_package_share_directory('piper_teleop')
    moveit_share = get_package_share_directory('piper_with_gripper_moveit')

    # Option: camera:=false starts everything except the hand tracker
    camera_arg = DeclareLaunchArgument(
        'camera', default_value='true', description='Start the hand tracker (webcam)')

    # 1. The virtual twin: robot_state_publisher + RViz (your existing launch file)
    twin = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(teleop_share, 'launch', 'twin.launch.py'))
    )

    # 2. MoveIt's IK and planning server, from AgileX's MoveIt configuration
    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(moveit_share, 'launch', 'move_group.launch.py'))
    )

    # 3. Your controller (it waits for /compute_ik on its own)
    controller = Node(
        package='piper_teleop',
        executable='teleop_controller_v2',
        output='screen',
    )

    # 4. Your hand tracker
    tracker = Node(
        package='piper_teleop',
        executable='hand_tracker_v2',
        output='screen',
        condition=IfCondition(LaunchConfiguration('camera')),
    )

    return LaunchDescription([camera_arg, twin, move_group, controller, tracker])