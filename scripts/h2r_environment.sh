#!/usr/bin/env bash
# Dedicated environment; does not reuse an existing IsaacLab checkout or venv.
set -euo pipefail
prefix=${1:?Usage: bash scripts/h2r_environment.sh ENV_PREFIX ISAACLAB_DIR}
isaaclab_dir=${2:?Provide an independent IsaacLab dependency checkout}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [ ! -x "$prefix/bin/python" ]; then uv venv --python 3.11.16 "$prefix"; fi
if [ ! -d "$isaaclab_dir/.git" ]; then
  git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git "$isaaclab_dir"
fi
test "$(git -C "$isaaclab_dir" rev-parse HEAD)" = 3c6e67bb5c7ada942a6d1884ab69338f57596f77
uv pip install --python "$prefix/bin/python" --index-strategy unsafe-best-match \
  --constraint "$repo/scripts/h2r_runtime_constraints.txt" \
  --build-constraints "$repo/scripts/h2r_build_constraints.txt" \
  --index https://pypi.nvidia.com \
  --default-index https://pypi.org/simple \
  'isaacsim[all,extscache]==5.1.0.0' 'torch==2.7.0' 'torchvision==0.22.0' \
  'numpy==1.26.0' 'warp-lang==1.9.1' 'drake==1.51.1' \
  -e "$isaaclab_dir/source/isaaclab" \
  -e "$isaaclab_dir/source/isaaclab_assets" \
  -e "$isaaclab_dir/source/isaaclab_tasks" \
  -e "$isaaclab_dir/source/isaaclab_rl[rsl-rl]" \
  -e "$repo/source/regrind[retargeting]"
