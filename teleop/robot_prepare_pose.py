"""
启动方式：
python robot_prepare_pose.py --arm G1_29 --motion --pose zero
python robot_prepare_pose.py --arm G1_29 --motion --pose hands_up
python robot_prepare_pose.py --arm G1_29 --motion --pose zero --ee inspire1
"""
import argparse
import os
import sys
import time
from multiprocessing import Array, Lock

import numpy as np

import logging_mp
logging_mp.basic_config(level=logging_mp.INFO)

logger_mp = logging_mp.get_logger(__name__)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from teleop.robot_control.robot_arm import (
    G1_29_ArmController,
    G1_23_ArmController,
    H1_2_ArmController,
    H1_ArmController,
)
from teleop.robot_control.robot_hand_inspire import Inspire_Controller


def build_arm_controller(arm: str, motion: bool, sim: bool):
    if arm == "G1_29":
        return G1_29_ArmController(motion_mode=motion, simulation_mode=sim)
    if arm == "G1_23":
        return G1_23_ArmController(simulation_mode=sim)
    if arm == "H1_2":
        return H1_2_ArmController(simulation_mode=sim)
    if arm == "H1":
        return H1_ArmController(simulation_mode=sim)
    raise ValueError(f"Unsupported arm type: {arm}")


def build_inspire_open_hand_controller(sim: bool):
    # Keep right hand all zeros and set left index-4 marker so control_process
    # stays on default target (all ones => fully open).
    left_hand_pos_array = Array("d", 75, lock=True)
    right_hand_pos_array = Array("d", 75, lock=True)
    with left_hand_pos_array.get_lock():
        temp_left = np.zeros((25, 3), dtype=np.float64)
        temp_left[4] = np.array([-1.13, 0.3, 0.15], dtype=np.float64)
        left_hand_pos_array[:] = temp_left.flatten()
    with right_hand_pos_array.get_lock():
        right_hand_pos_array[:] = np.zeros(75, dtype=np.float64)

    dual_hand_data_lock = Lock()
    dual_hand_state_array = Array("d", 12, lock=False)
    dual_hand_action_array = Array("d", 12, lock=False)
    controller = Inspire_Controller(
        left_hand_pos_array,
        right_hand_pos_array,
        dual_hand_data_lock,
        dual_hand_state_array,
        dual_hand_action_array,
        simulation_mode=sim,
    )
    return controller


def get_hands_up_target(arm: str) -> np.ndarray:
    # Joint order follows each *JointArmIndex enum in robot_arm.py.
    if arm == "G1_29":
        # [L shoulder pitch/roll/yaw, L elbow, L wrist r/p/y, R shoulder pitch/roll/yaw, R elbow, R wrist r/p/y]
        return np.array(
            [0.10559805, 0.02726714, -0.01210221, -0.33341318, -0.22513399, -0.02627627, -0.15437093,
            0.1273793 , -0.1674708 , -0.11544029, -0.40095493,  0.44332668,  0.11566751,  0.3936641], 
            dtype=np.float32,
        )
        # return np.array(
        #     [0, 0, 0, 1, 0, 0, 0,
        #     0, 0, 0, 1, 0, 0, 0],
        #     dtype=np.float32,
        # )
    
        
    if arm == "G1_23":
        # [L shoulder pitch/roll/yaw, L elbow, L wrist roll, R shoulder pitch/roll/yaw, R elbow, R wrist roll]
        return np.array(
            [-1.20, 0.20, 0.00, 0.30, 0.00,
             -1.20, -0.20, 0.00, 0.30, 0.00],
            dtype=np.float64,
        )
    if arm == "H1_2":
        # [L shoulder p/r/y, L elbow pitch/roll, L wrist p/y, R shoulder p/r/y, R elbow pitch/roll, R wrist p/y]
        return np.array(
            [-1.20, 0.20, 0.00, 0.50, 0.00, 0.00, 0.00,
             -1.20, -0.20, 0.00, 0.50, 0.00, 0.00, 0.00],
            dtype=np.float64,
        )
    if arm == "H1":
        # [L shoulder pitch/roll/yaw, L elbow, R shoulder pitch/roll/yaw, R elbow]
        return np.array(
            [-1.20, 0.20, 0.00, 0.30,
             -1.20, -0.20, 0.00, 0.30],
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported arm type: {arm}")


def move_dual_arm_to_target(
    arm_ctrl,
    q_target: np.ndarray,
    tolerance: float = 0.08,
    max_attempts: int = 140,
    dt: float = 0.05,
):
    q_target = np.asarray(q_target, dtype=np.float64).reshape(-1)
    current_q = arm_ctrl.get_current_dual_arm_q()
    if q_target.shape != current_q.shape:
        raise ValueError(
            f"q_target shape mismatch, expected {current_q.shape}, got {q_target.shape}"
        )

    tauff_target = np.zeros_like(q_target)
    arm_ctrl.ctrl_dual_arm(q_target, tauff_target)

    for _ in range(max_attempts):
        current_q = arm_ctrl.get_current_dual_arm_q()
        if np.all(np.abs(current_q - q_target) < tolerance):
            return True
        time.sleep(dt)
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Move robot arms to prepare pose."
    )
    parser.add_argument(
        "--arm",
        type=str,
        choices=["G1_29", "G1_23", "H1_2", "H1"],
        default="G1_29",
        help="Select arm controller.",
    )
    parser.add_argument(
        "--motion",
        action="store_true",
        help="Enable motion mode (only effective for G1_29).",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Enable simulation mode.",
    )
    parser.add_argument(
        "--pose",
        type=str,
        choices=["zero", "hands_up"],
        default="zero",
        help="Target prepare pose: zero=all arm joints to zero, hands_up=raise both hands.",
    )
    parser.add_argument(
        "--ee",
        type=str,
        choices=["none", "inspire1"],
        default="none",
        help="End-effector control for prepare script. Use inspire1 to open both hands on zero pose.",
    )
    parser.add_argument(
        "--hand-open-hold",
        type=float,
        default=2.0,
        help="Seconds to keep inspire open-hand command active after zero pose.",
    )
    args = parser.parse_args()

    logger_mp.info(f"args: {args}")
    arm_ctrl = build_arm_controller(args.arm, args.motion, args.sim)
    hand_ctrl = None

    try:
        if args.pose == "zero" and args.ee == "inspire1":
            hand_ctrl = build_inspire_open_hand_controller(args.sim)
            logger_mp.info("Inspire1 open-hand controller started (target = all ones).")

        current_q = arm_ctrl.get_current_dual_arm_q()
        logger_mp.info(f"Current dual-arm q before prepare:\n{current_q}")
        if args.pose == "zero":
            q_target = np.array(
                [
                    0.288472, 0.103686, -0.011816, 0.982635, 0.011625, 0.100614, -0.030971,
                    0.288388, -0.115538, 0.015759, 0.985067, -0.099098, 0.093573, 0.021898,
                ],
                dtype=np.float64,
            )
            success = move_dual_arm_to_target(arm_ctrl, q_target)
            if success:
                logger_mp.info("Both arms reached zero pose.")
            else:
                logger_mp.warning("zero pose may not be fully reached within timeout.")
            if hand_ctrl is not None:
                time.sleep(max(0.0, args.hand_open_hold))
        elif args.pose == "hands_up":
            q_target = get_hands_up_target(args.arm)
            success = move_dual_arm_to_target(arm_ctrl, q_target)
            if success:
                logger_mp.info("Both arms reached hands_up pose.")
            else:
                logger_mp.warning("hands_up pose may not be fully reached within timeout.")
        final_q = arm_ctrl.get_current_dual_arm_q()
        logger_mp.info(f"Dual-arm q after prepare:\n{final_q}")
    except KeyboardInterrupt:
        logger_mp.info("Interrupted by user.")


if __name__ == "__main__":
    main()
