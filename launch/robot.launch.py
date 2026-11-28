import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler, LogInfo, EmitEvent)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    teleop_share = get_package_share_directory('piper_teleop')
    driver_share = get_package_share_directory('piper')

    can_port = LaunchConfiguration('can_port')
    can_arg = DeclareLaunchArgument('can_port', default_value='can0',
                                    description='CAN interface of the arm')

    # Step 1: move the real arm to zero (exits with 0 on success)
    go_zero = Node(
        package='piper_teleop',
        executable='go_zero',
        arguments=[can_port],
        output='screen',
    )

    # Step 2a: AgileX's driver (passes /joint_states to the real arm)
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(driver_share, 'launch', 'start_single_piper.launch.py')),
        launch_arguments={'can_port': can_port,
                          'auto_enable': 'true',
                          'gripper_val_mutiple': '2',
                          'gripper_exist': 'false'}.items(),
    )

    # Step 2b: everything else (twin, MoveIt, controller, hand tracker)
    teleop = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(teleop_share, 'launch', 'teleop.launch.py'))
    )

    def after_go_zero(event, context):
        if event.returncode != 0:
            return [LogInfo(msg='go_zero FAILED: not starting the driver or teleop.'),
                    EmitEvent(event=Shutdown(reason='go_zero failed'))]
        return [LogInfo(msg='Arm at zero: starting the driver and teleop.'), driver, teleop]

    start_rest = RegisterEventHandler(
        OnProcessExit(target_action=go_zero, on_exit=after_go_zero)
    )

    return LaunchDescription([can_arg, go_zero, start_rest])