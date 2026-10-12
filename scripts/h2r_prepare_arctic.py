"""Map an immutable bench source reference into native REGRIND demo files.

No robot IK is fabricated here; retarget_hand_object.py consumes demo_30fps.h5.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from retarget_hand_object import interpolate_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.bundle / "reference.json").read_text())
    source = args.bundle / "reference.npz"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if meta["reference_sha256"] != digest:
        raise ValueError("Changed source arrays")
    if meta["object"] != "scissors" or meta["reference_hz"] != 30 or meta["speed"] != 1:
        raise ValueError("This scoped adapter expects original-speed 30 Hz scissors")
    a = np.load(source, allow_pickle=False)
    mano = np.column_stack((Rotation.from_rotvec(a["right_mano_rot"]).as_quat(scalar_first=True),
                            a["right_mano_trans"]))
    obj = np.column_stack((a["object_quat_wxyz"], a["object_pos_m"]))
    articulation = a["object_hinge_rad"][:, None]
    args.output.mkdir(parents=True, exist_ok=False)
    for factor in (1, 4):
        data = (mano, a["right_joints_m"], obj, articulation)
        if factor != 1:
            data = interpolate_demo(*data, factor=factor)
        hand, joints, objects, hinge = data
        qpos = np.zeros((len(hand), 30))
        qpos[:, :3], qpos[:, 3:7], qpos[:, 7:8] = objects[:, 4:], objects[:, :4], hinge
        qpos[:, 8:11] = hand[:, 4:]
        qpos[:, 11:14] = Rotation.from_quat(hand[:, :4], scalar_first=True).as_euler("XYZ")
        with h5py.File(args.output / f"demo_{30*factor}fps.h5", "x") as f:
            f.create_dataset("qpos", data=qpos)
            f.create_dataset("mano_joint_coord", data=joints)
            f.create_dataset("time_s", data=np.arange(len(hand)) / (30*factor))
            f.attrs["unretargeted_finger_columns"] = True
            f.attrs["reference_sha256"] = digest
    result = {"kind": "common_task_input_mapping", "reference_sha256": digest,
              "frames_30hz": len(mano), "frames_120hz": (len(mano)-1)*4+1,
              "duration_s": meta["duration_s"], "episode_length_s": len(mano)/30,
              "object_scale": 1, "hand": "right", "robot_ik_present": False,
              "wrist_translation": "original MANO trans, not decoded wrist joint0"}
    (args.output / "input.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
