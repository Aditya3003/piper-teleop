import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    description_share = get_package_share_directory('piper_description')

    # AgileX's model (new version, matching firmware >= S-V1.6-3) and their RViz view
    xacro_file = os.path.join(description_share, 'urdf', 'piper_description.xacro')
    rviz_config = os.path.join(description_share, 'rviz', 'piper_ctrl.rviz')
    robot_description = xacro.process_file(xacro_file).toxml()

    # Launch option: gui:=true opens the slider window
    gui_arg = DeclareLaunchArgument(
        'gui', default_value='false',
        description='Open the joint slider window (do not combine with your own nodes)')

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )

    joint_sliders = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        condition=IfCondition(LaunchConfiguration('gui')),
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        output='screen',
    )

    return LaunchDescription([gui_arg, robot_state_publisher, joint_sliders, rviz])