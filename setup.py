import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'piper_teleop'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sai Krishna Aditya Kambhampati',
    maintainer_email='sai.krishna.aditya.kambhampati@robotum.info',
    description='Gesture teleoperation of the AgileX PiPER arm with MediaPipe and MoveIt 2',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pose_sequencer = piper_teleop.pose_sequencer:main',
            'ik_follower = piper_teleop.ik_follower:main',
            'hand_tracker = piper_teleop.hand_tracker:main',
            'teleop_controller = piper_teleop.teleop_controller:main',
            'go_zero = piper_teleop.go_zero:main',
            'hand_tracker_v2 = piper_teleop.hand_tracker_v2:main',
            'teleop_controller_v2 = piper_teleop.teleop_controller_v2:main',
        ],
    },
)
