import sys
import time
from piper_sdk import C_PiperInterface_V2

SPEED_PERCENT = 10        # slow
TOLERANCE = 2000          # 0.001 degrees -> 2 degrees
TIMEOUT = 30.0            # s to reach zero
ENABLE_TIMEOUT = 5.0      # s to enable


def joint_values(piper):
    """The six measured joint angles, in 0.001 degrees."""
    js = piper.GetArmJointMsgs().joint_state
    return [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]


def main():
    can_port = sys.argv[1] if len(sys.argv) > 1 else 'can0'
    piper = C_PiperInterface_V2(can_port)
    piper.ConnectPort()
    time.sleep(0.5)

    print(f'[go_zero] Starting angles (0.001 deg): {joint_values(piper)}')

    # Enable, with a timeout
    start = time.time()
    while not piper.EnablePiper():
        if time.time() - start > ENABLE_TIMEOUT:
            print('[go_zero] ERROR: could not enable the arm.')
            sys.exit(1)
        time.sleep(0.01)
    print('[go_zero] Enabled.')

    # Joint motion in CAN control mode, slow
    piper.MotionCtrl_2(0x01, 0x01, SPEED_PERCENT, 0x00)

    # Send zero until every joint is within tolerance, or time runs out
    start = time.time()
    while time.time() - start < TIMEOUT:
        piper.JointCtrl(0, 0, 0, 0, 0, 0)
        values = joint_values(piper)
        if all(abs(v) <= TOLERANCE for v in values):
            print(f'[go_zero] At zero: {values}')
            sys.exit(0)
        time.sleep(0.02)

    print(f'[go_zero] ERROR: zero not reached within {TIMEOUT:.0f} s. Angles: {joint_values(piper)}')
    sys.exit(1)


if __name__ == '__main__':
    main()