"""Explicit 1x ARCTIC task adaptation; native benchmark recipes remain separate."""
import json
import math
import os
from pathlib import Path
import h5py

from isaaclab.utils import configclass
from regrind.objects.scissors import SCISSORS_OBJECT_CFG
from .leap_scissors_env_cfg import LeapHandScissorsEnvCfg


@configclass
class H2RLeapScissorsEnvCfg(LeapHandScissorsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        root = Path(os.environ["H2R_REGRIND_INPUT"])
        mapping = json.loads((root / "input.json").read_text())
        self.h2r_reference_sha256 = mapping["reference_sha256"]
        self.episode_length_s = mapping["episode_length_s"]
        reference = root / "retargeted.h5"
        with h5py.File(reference) as f:
            sample_hz = int(f.attrs["sample_hz"])
        self.commands.motion.demo_path = str(root / f"demo_{sample_hz}fps.h5")
        self.commands.motion.retargeted_traj_path = str(reference)
        self.commands.motion.demo_dt = 1/sample_hz
        # The native loader rescales to episode_length-1 intervals. Verify that
        # its frame count leaves the common physical span unchanged.
        steps = math.ceil(self.episode_length_s / (self.decimation*self.sim.dt))
        if steps != mapping["frames_30hz"]:
            raise ValueError("Native episode discretization changes source timing")
        self.scene.object = SCISSORS_OBJECT_CFG.replace(prim_path="{ENV_REGEX_NS}/Object")
        self.commands.motion.keypoint_scale = 1.
        self.scene.table.init_state.pos = (0., 0., -.2)  # original 0.4 m slab, top at floor z=0
        self.scene.robot.spawn.rigid_props.disable_gravity = False
        self.commands.motion.debug_vis = False


@configclass
class H2RLeapScissorsEnvCfg_PLAY(H2RLeapScissorsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.commands.motion.rsi_enabled = False
        self.commands.motion.traj_aug_enabled = False
        self.events = self.events.replace(curriculum_gravity=None, curriculum_random_push_object=None,
                                         curriculum_random_push_robot=None)
        self.sim.gravity = (0., 0., -9.81)
