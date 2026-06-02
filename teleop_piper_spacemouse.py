import argparse
import time

import pyspacemouse
from piper_sdk import C_PiperInterface_V2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpaceMouse teleop for Piper.")
    parser.add_argument("--can-port", type=str, default="can0")
    parser.add_argument("--factor", type=int, default=1000)
    parser.add_argument("--sleep", type=float, default=0.01)
    parser.add_argument("--x", type=float, default=300.614)
    parser.add_argument("--y", type=float, default=-12.185)
    parser.add_argument("--z", type=float, default=282.341)
    parser.add_argument("--rx", type=float, default=-179.351)
    parser.add_argument("--ry", type=float, default=23.933)
    parser.add_argument("--rz", type=float, default=177.934)
    parser.add_argument("--open-gripper", type=float, default=0.08)
    parser.add_argument("--closed-gripper", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    piper = C_PiperInterface_V2(args.can_port)
    piper.ConnectPort()
    while not piper.EnablePiper():
        time.sleep(0.01)
    piper.GripperCtrl(0, 1000, 0x01, 0)

    factor = args.factor
    x = round(args.x * factor)
    y = round(args.y * factor)
    z = round(args.z * factor)
    rx = round(args.rx * factor)
    ry = round(args.ry * factor)
    rz = round(args.rz * factor)
    joint_6 = round(args.open_gripper * 1000 * 1000)

    piper.MotionCtrl_2(0x01, 0x00, 100, 0x00)
    piper.EndPoseCtrl(x, y, z, rx, ry, rz)
    piper.GripperCtrl(abs(joint_6), 1000, 0x01, 0)

    with pyspacemouse.open() as device:
        while True:
            state = device.read()
            state_x = round(state.x * factor)
            state_y = round(state.y * factor)
            state_z = round(state.z * factor)

            x = round(x + state_x)
            y = round(y + state_y)
            z = round(z + state_z)
            rx = round(rx + state.roll * factor)
            ry = round(ry + state.pitch * factor)
            rz = round(rz + state.yaw * factor)

            piper.MotionCtrl_2(0x01, 0x00, 100, 0x00)
            piper.EndPoseCtrl(x, y, z, rx, ry, rz)

            if state.buttons[0]:
                joint_6 = round(args.open_gripper * 1000 * 1000)
            elif state.buttons[1]:
                joint_6 = round(args.closed_gripper * 1000 * 1000)
            piper.GripperCtrl(abs(joint_6), 1000, 0x01, 0)

            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
    
