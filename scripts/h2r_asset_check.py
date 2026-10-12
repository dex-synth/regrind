"""Export native LeapHand FK at several configurations for asset conversion checks."""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args, fast_shutdown=False).app

import torch
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg
from regrind.robots.free_leap_right_hand import FREE_LEAP_RIGHT_HAND_CFG

try:
    sim = SimulationContext(SimulationCfg(dt=1/120, device=args.device))
    robot = Articulation(FREE_LEAP_RIGHT_HAND_CFG.replace(prim_path="/World/Robot"))
    sim.reset()
    samples = []
    for fraction in (0., .25, .6):
        limits = robot.data.soft_joint_pos_limits
        pos = torch.zeros_like(robot.data.joint_pos) if fraction == 0 else (
            limits[:, :, 0] * (1-fraction) + limits[:, :, 1] * fraction)
        root = robot.data.default_root_state.clone()
        root[:, :3] = torch.tensor([.13, -.21, 1.1], device=args.device)
        root[:, 3:7] = torch.tensor([.923879533, 0, 0, .382683432], device=args.device)
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(pos, torch.zeros_like(pos))
        robot.update(sim.get_physics_dt())
        samples.append({"root_state": robot.data.root_state_w[0].tolist(),
                        "joint_pos": robot.data.joint_pos[0].tolist(),
                        "body_pose": robot.data.body_state_w[0, :, :7].tolist()})
    args.output.write_text(json.dumps({"joint_names": robot.joint_names, "body_names": robot.body_names,
                                     "samples": samples}, indent=2) + "\n")
    print("Native FK samples written", flush=True)
finally:
    app.close(wait_for_replicator=False)
