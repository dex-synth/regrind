"""CPU-only Viser playback of a recorded native REGRIND policy episode.

Needs numpy and viser; does not import IsaacLab or execute the policy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import viser


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="Optional matching common human demonstration")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--status", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.recording / "recording.json").read_text())
    for filename, field in (("trajectory.npz", "trajectory_sha256"), ("meshes.npz", "meshes_sha256")):
        if digest(args.recording / filename) != meta[field]:
            raise ValueError(f"Recording changed: {filename}")
    with np.load(args.recording / "trajectory.npz", allow_pickle=False) as arrays:
        poses = arrays["body_pose_wxyz"].copy()
        times = arrays["time_s"].copy()
        hinge = arrays["object_joint_pos"].copy()
    if (poses.shape != (len(times), len(meta["body_names"]), 7)
            or not np.isfinite(poses).all() or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)
            or not np.allclose(np.linalg.norm(poses[:, :, 3:], axis=-1), 1., atol=1e-4)):
        raise ValueError("Invalid recorded physical poses or clock")
    source = None
    if args.bundle:
        if digest(args.bundle / "reference.npz") != meta["source_reference_sha256"]:
            raise ValueError("Human overlay belongs to a different source demonstration")
        with np.load(args.bundle / "reference.npz", allow_pickle=False) as arrays:
            source = {key: arrays[key].copy() for key in
                      ("time_s", "source_frame", "right_vertices_m", "right_faces")}
    with socket.socket() as probe:
        probe.bind((args.host, args.port))
    server = viser.ViserServer(host=args.host, port=args.port, label="REGRIND · Native policy rollout")
    server.scene.set_up_direction("+z")
    bodies = [server.scene.add_frame(f"/bodies/body_{i}", show_axes=False,
                                    position=pose[:3], wxyz=pose[3:])
              for i, pose in enumerate(poses[0])]
    with np.load(args.recording / "meshes.npz", allow_pickle=False) as meshes:
        for mesh in meta["meshes"]:
            server.scene.add_mesh_simple(
                f"/bodies/body_{mesh['body_index']}/{mesh['key']}",
                vertices=meshes[mesh["key"]+"_vertices"], faces=meshes[mesh["key"]+"_faces"],
                color=tuple(mesh["color"]), side="double")
    server.scene.add_grid("/floor", width=2., height=2., cell_size=0.1, plane="xy")
    human = None
    if source is not None:
        human = server.scene.add_mesh_simple(
            "/human/right", vertices=source["right_vertices_m"][0], faces=source["right_faces"],
            color=(120, 220, 165), opacity=0.3, side="double", visible=False)
    server.gui.add_markdown(
        "**REGRIND · Native physical rollout**\n\n"
        f"Checkpoint: `{Path(meta['checkpoint']).name}` · seed {meta['seed']}\n\n"
        "Saved IsaacLab policy execution; not a common benchmark score.\n\n"
        "Blue: scissors bottom · Orange: scissors top.\n\n"
        f"End: `{meta['end_reason']}` "
        f"{', '.join(meta['terminal_terms'])}\n\n"
        f"Coverage: {times[-1]:.3f} / {meta['source_duration_s']:.3f} s. No reset stitching.")
    with server.gui.add_folder("Playback"):
        frame = server.gui.add_slider("Frame", min=0, max=len(times)-1, step=1, initial_value=0)
        playing = server.gui.add_checkbox("Play", initial_value=False)
        loop = server.gui.add_checkbox("Loop", initial_value=True)
        speed = server.gui.add_slider("Speed", min=0.25, max=2., step=0.25, initial_value=1.)
        restart = server.gui.add_button("First frame")
        information = server.gui.add_markdown("")
    with server.gui.add_folder("View"):
        show_human = server.gui.add_checkbox("Human demonstration", initial_value=False, disabled=human is None)
        reset_camera = server.gui.add_button("Reset camera")
    center = np.mean(poses[0, :, :3], axis=0)

    def set_camera(client):
        client.camera.up_direction = (0., 0., 1.)
        client.camera.look_at = tuple(center)
        client.camera.position = tuple(center + np.array([.38, -.55, .3]))

    @server.on_client_connect
    def on_connect(client):
        set_camera(client)

    @reset_camera.on_click
    def on_camera(event):
        if event.client is not None:
            set_camera(event.client)

    @restart.on_click
    def on_restart(_):
        playing.value = False
        frame.value = 0

    @show_human.on_update
    def on_human(_):
        if human is not None:
            human.visible = show_human.value

    def render(index):
        with server.atomic():
            for handle, pose in zip(bodies, poses[index]):
                handle.position = pose[:3]
                handle.wxyz = pose[3:]
            source_label = ""
            if human is not None:
                source_index = int(np.argmin(abs(source["time_s"]-times[index])))
                human.vertices = source["right_vertices_m"][source_index]
                source_label = f"Nearest human source frame: **{source['source_frame'][source_index]}**  \n"
            information.content = (
                f"Time: **{times[index]:.3f} / {times[-1]:.3f} s**  \n"
                f"Scissors hinge: **{hinge[index, 0]:.3f} rad**  \n" + source_label)
        server.flush()

    render(0)
    report = {"kind": meta["kind"], "common_benchmark_result": False, "status": "ready",
              "pid": os.getpid(), "host": args.host, "port": server.get_port(),
              "recording": str(args.recording), "frames": len(times), "duration_s": float(times[-1]),
              "body_names": meta["body_names"], "mesh_count": len(meta["meshes"]),
              "checkpoint_sha256": meta["checkpoint_sha256"],
              "trajectory_sha256": meta["trajectory_sha256"]}
    if args.status:
        args.status.parent.mkdir(parents=True, exist_ok=True)
        args.status.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)
    previous = 0
    next_tick = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if playing.value and now >= next_tick:
                if frame.value < len(times)-1:
                    frame.value += 1
                elif loop.value:
                    frame.value = 0
                else:
                    playing.value = False
                next_tick = now + meta["physics_dt_s"] / speed.value
            elif not playing.value:
                next_tick = now
            index = int(frame.value)
            if index != previous:
                render(index)
                previous = index
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
