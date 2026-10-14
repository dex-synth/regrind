# h2r_bench 共同任务入口

方法专用示范转换、交互网格 IK、PPO、观测与控制解码均在本仓库执行。共同评估环境由外部 bench 持有。原生 2× 剪刀配方与以下 1× ARCTIC 适配分别报告。

## 环境与构建

Ubuntu 22.04 独立环境配方为 `bash scripts/h2r_environment.sh /opt/h2r/regrind /opt/h2r/IsaacLab`。运行时约束保存于 `scripts/h2r_runtime_constraints.txt`；独立 IsaacLab 固定为 v2.3.0。首次运行 Isaac Sim 须按许可证接受 EULA；不默认同意遥测。

在 REGRIND 仓库目录执行，输入路径由本地环境提供：

```bash
export REGRIND_ROOT=/workspace/regrind
export REGRIND_DATA_DIR=/workspace/regrind/data
export H2R_REGRIND_INPUT="$H2R_PREPARED"
/opt/h2r/regrind/bin/python scripts/h2r_prepare_arctic.py \
  --bundle "$H2R_REFERENCE" --output "$H2R_PREPARED"
/opt/h2r/regrind/bin/python scripts/retarget_hand_object.py \
  --robot leaphand --object scissors --demo "$H2R_PREPARED/demo_30fps.h5" \
  --object-urdf "$H2R_ASSET/scissors.urdf" --object-scale 1 --no-table \
  --line-search-steps 10 --interpolation-factor 4 --solver clarabel --no-visualize \
  --out "$H2R_PREPARED/retargeted.h5" --init-output "$H2R_PREPARED/initial.json"
```

转换保持全部源帧、1× 尺度和物理时长。人手 wrist 使用原始 MANO `trans`，不以解码 joint 0 代替。未运行 IK 时，demo 中的机器人关节列仅为显式占位；不能用于训练或当作方法结果。

共同 IK 显式启用仓库已有 backtracking，默认原生路径仍为关闭。Clarabel 与原始 Mosek 求解配方分别记录。120 Hz 只改变参考采样密度；不改变 30 Hz 源任务的播放时间。回溯中去掉未使用的 Jacobian 计算，两帧全部输出字段已核对一致。

## 原生训练与外部控制

共同配置通过 `H2R_REGRIND_INPUT` 读取示范与 IK。训练 ID 为 `Regrind-H2R-LeapHand-Scissors-v0`，部署 ID 为 `Regrind-H2R-LeapHand-Scissors-Play-v0`。原生训练仍可保留自己的随机化／课程；这些设置无权覆盖 bench 物理环境。

```bash
/opt/h2r/regrind/bin/python scripts/h2r_task_check.py \
  --output "$H2R_PREPARED/native-task-check.json" --headless --device cuda:0
/opt/h2r/regrind/bin/python scripts/rsl_rl/train.py \
  --task Regrind-H2R-LeapHand-Scissors-v0 --num_envs "$H2R_NUM_ENVS" \
  --max_iterations "$H2R_ITERATIONS" --seed 0 --logger tensorboard --headless --device cuda:0
/opt/h2r/regrind/bin/python scripts/h2r_controller_server.py \
  --task Regrind-H2R-LeapHand-Scissors-Play-v0 --checkpoint "$H2R_CHECKPOINT" \
  --socket "$H2R_SOCKET" --seed 0 --headless --device cuda:0
```

训练入口在当前目录的 `logs/rsl_rl/` 写入日志，需按运行目录保存；检查点选择与预算须在正式实验前确定。原生 loader 将 `episode_length-1` 个区间映射到示范时长，因此 N 个 30 Hz 源帧使用 `episode_length_s=N/30`，实际参考覆盖 `(N-1)/30` 秒。`h2r_task_check.py` 核对 loader 的 speed factor 为 1，检查 1× 物体与短物理推进；它不计入共同评估成绩。

## 状态与执行语义

`h2r-state-control-v2` 使用常驻 Unix socket JSON lines。`robot`、`object` 均提供根 link 位姿、根 body COM 世界速度、根 COM 在 link 中的位置 `root_com_local_m`，以及有名称的关节位置／速度。COM 偏移必填，避免将 URDF 的 COM 速度直接当作 USD 另一点的速度。方法将刚体 twist 换算到私有 COM，导出 wrench 时再换算到评估 root COM。

外部控制器保留原生 actor、归一化、观测延迟／噪声与 startup 校准、动作管理器、30 Hz 策略和 120 Hz 根部 PD。私有状态镜像不推进评估世界；每个低层 tick 都读取真实状态。控制只包含手指目标和根部 wrench，评估中不传递物体辅助力、课程重力或方法 reset。

`scripts/h2r_controller_check.py` 核对 16 步原生控制及不同 COM 表示下的状态／力矩等价；`--task` 可选择对应部署配置。Startup seed 也是部署身份的一部分，不能仅记录 episode reset seed。

## 原生策略的 Viser 回放

`scripts/h2r_record_native_play.py` 加载指定 checkpoint，复用原生推理策略、归一化、动作 wrapper 和 `env.step`。单环境从固定起点执行，以原生 120 Hz 保存真实 link 位姿，在首次终止或源片段末尾停止；记录在自动 reset 前取得，不拼接多次 episode。沿用 H2R Play 的完整重力、关闭 RSI／轨迹增强，保留其余原生部署设置。它是方法环境诊断，不生成共同 benchmark 分数。

在上文 `REGRIND_ROOT`、`REGRIND_DATA_DIR`、`H2R_REGRIND_INPUT` 配置下执行：

```bash
/opt/h2r/regrind/bin/python scripts/h2r_record_native_play.py \
  --checkpoint "$H2R_CHECKPOINT" --output "$H2R_NATIVE_PLAY" \
  --seed 0 --headless --device cuda:0
"$H2R_VISER_PYTHON" scripts/h2r_view_native_play.py \
  --recording "$H2R_NATIVE_PLAY" --bundle "$H2R_REFERENCE" \
  --host 127.0.0.1 --port 8086
```

采集目录必须是新目录，保存 `recording.json`、`trajectory.npz`、`meshes.npz`，含 checkpoint／输入 hash、实际终止、时钟与原生 USD 视觉网格。回放解释器只需 `numpy` 和 `viser`（已验证 Viser 1.1.1），无须 IsaacLab；也不导入其他方法的模块。`--bundle` 可省略，提供时校验源示范 hash，并可叠加最近 30 Hz 源帧的人手。页面支持播放、逐帧、速度、循环和相机复位。底部剪刀蓝色、顶部橙色仅为显示配色。

回放直接使用已记录的原生物理 link 位姿和对应 USD 几何，不重新求解 IK、不逐帧写入物体状态来生成执行结果。检查 HTTP／WebSocket 与帧位姿一致性不等于检查过浏览器截图，应分别报告。

Isaac Sim 在当前组合中完整 shutdown 曾出现退出时崩溃；常驻入口采用原生 fast shutdown，Python 异常在退出前打印并显式保留非零状态，避免被 fast shutdown 掩盖。已写出的检查报告和进程退出状态须分别核对。

目前已完成共同任务的 401 帧 IK、speed factor 为 1 的全长 loader 核对、固定 100 轮／128 env 开发训练，以及同一 ARCTIC 片段的 400 步独立 MuJoCo 物理评估。物体跟踪失败；短训练仍处于原生重力课程初始阶段，不能代表论文性能。详细指标与产物见 bench 的对应运行记录，也不能将原生 2× 任务的 checkpoint 冒充共同 1× 任务训练结果。
