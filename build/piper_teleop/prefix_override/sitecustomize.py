import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/kskaditya/piper_ws/src/piper_teleop/install/piper_teleop'
