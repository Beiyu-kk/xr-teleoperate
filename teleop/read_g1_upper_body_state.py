import argparse
import time
from typing import List, Tuple

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as hg_LowState

from robot_control.robot_arm import G1_29_JointArmIndex


def get_joint_layout() -> List[Tuple[str, int]]:
    # Keep the same order as G1_29_JointArmIndex so output is consistent with control code.
    return [(joint.name, joint.value) for joint in G1_29_JointArmIndex]


def format_joint_line(name: str, q: float, dq: float) -> str:
    return f"{name:20s} q={q:+.6f}  dq={dq:+.6f}"


def main():
    parser = argparse.ArgumentParser(
        description="Read current Unitree G1 upper-body (14 arm DoF) joint states from rt/lowstate."
    )
    parser.add_argument("--sim", action="store_true", help="Use simulation DDS domain (ChannelFactoryInitialize(1)).")
    parser.add_argument("--hz", type=float, default=10.0, help="Print frequency in Hz when streaming.")
    parser.add_argument("--once", action="store_true", help="Read once and exit.")
    args = parser.parse_args()

    if args.hz <= 0:
        parser.error("--hz must be > 0")

    ChannelFactoryInitialize(1 if args.sim else 0)
    sub = ChannelSubscriber("rt/lowstate", hg_LowState)
    sub.Init()

    joints = get_joint_layout()
    period = 1.0 / args.hz

    print("Waiting for rt/lowstate ...")
    try:
        while True:
            msg = sub.Read()
            if msg is None:
                time.sleep(0.01)
                continue

            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[{ts}] G1 upper-body 14-DoF joint state")
            for name, idx in joints:
                motor = msg.motor_state[idx]
                print(format_joint_line(name, motor.q, motor.dq))

            if args.once:
                break

            time.sleep(period)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
