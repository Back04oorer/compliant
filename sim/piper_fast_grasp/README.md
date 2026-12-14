# NERO 桌面抓取

环境从仓库内的 [NERO + AGX Gripper URDF](../assets/agx_arm_description/nero_with_gripper.urdf) 构建七轴机械臂、法兰和对称滑动夹爪，读取官方 STL 碰撞几何、关节轴、限位和惯量。桌面、相机和 55 g 盒子由 `tabletop.xml` 定义。接触摩擦、驱动增益、相机与初始姿态是仿真参数。

```bash
python -m pip install mujoco gymnasium numpy opencv-python-headless
MUJOCO_GL=egl python -m sim.piper_fast_grasp.demo --episodes 1 --seed 2
MUJOCO_GL=egl python -m sim.piper_fast_grasp.demo --episodes 1 --seed 2 --open-jaws
```

动作依次是 XYZ 位移、偏航和 0–100 mm 总开度。Pose PPO 使用 25 维输入。前 7 维是盒子在 MuJoCo 世界坐标系中的位置 XYZ（米）和四元数 WXYZ。后 18 维依次是七个臂关节的位置、速度、两指位置和两指驱动力。策略和价值网络均为 MLP，相机仅供看板和视频使用。有效抓取要求双指接触、物体离开支撑面并抬高 5 cm，稳定保持 0.25 s。

### Pose PPO 和实时看板

在仓库根目录启动训练。训练机已有常驻的 [HTTPS 看板](https://zeno-5090-033.tail7dc424.ts.net/)，使用现有看板账号登录即可。新实验的发布步骤见[看板说明](../piper_compliance/README.md)。

```bash
python3 -m pip install stable-baselines3
MUJOCO_GL=egl python3 -m sim.piper_fast_grasp.train --live --steps 512 --envs 1 --eval-episodes 1
```

看板的「训练谱系」列出已发布的抓取和末端跟踪训练。续训和分支会挂在来源 checkpoint 对应的训练下。可以折叠分支，或点击节点查看进度、曲线、画面和已有的回放。上游训练缺少记录时，节点会显示已记录的来源名称。

`train` 和 `gpu_train` 在启动时会写入 `run.json`，保存启动配置、命令、工作目录和来源 checkpoint。点击谱系节点的「续训自」标签可打开来源训练。来源配置可用时，摆位范围、抬升目标等变化标为「任务变体」，奖励函数和奖励系数的变化标为「奖励调整」。展开「配置与 checkpoint 来源」可查看完整配置。历史记录会读取已有的 `config.json` 和进度文件。训练即使未使用 `--live` 也会登记，`--live` 为普通 Pose PPO 启用实时采样画面。启动或续训时使用新的输出目录，GPU 训练可以在该目录预先放入 `baseline.json`。

需要浏览器回放时，在训练参数中加入 `--rollout-save-steps 512` 并安装 FFmpeg。已有 Pose 检查点可通过 `--resume` 续训，或通过演示脚本的 `--policy` 查看策略执行。

### NERO 七轴辨识后的 MIT PPO

[随机初始化的 MIT PPO](../../docs/NERO_MIT_PPO.md) 使用 12 维输入、五维动作、实测状态 IK 和 1 秒稳持判据。训练入口为 `python -m sim.piper_fast_grasp.mit_ppo`。复用 v5 的推理接口，权重单独保存。

### Brian 右臂的实测关节反馈 PPO

本节和下一节使用 Legion 的实测摆位与本机夹爪标定 `config/student_right_gripper.json`。在项目根目录运行。此入口在 CPU MuJoCo 中按实测关节角计算 IK，与 TUI 的 G 共用关节和开度限速。策略第五维直接给出总开度。每个回合最多 12 秒，验收要求黑块相对静置位置抬升 0.20 m、双指内侧独立支撑、相对夹爪滑移不超过 3 mm，连续 1 秒。训练和验证使用按 30 Hz 更新的仿真位姿。实机使用 FoundationPose。

```bash
python -m sim.piper_fast_grasp.measured_ppo \
  --parent outputs/pose_student/deployment_align_01/student.pt \
  --layout runs/black_cube_placement_20261211_120023_brSe/measured.json \
  --output outputs/pose_student/measured_ppo_new_run
```

每轮使用三个固定验证摆位选权重，结束后在记录摆位和八个独立摆位做确定性回放。`student.pt` 保存在本次训练目录。

### 两秒内完成的黑块仿真实验

从训练起姿的第一条动作开始计时，使用 50 Hz 策略和 1 kHz MuJoCo 物理步。方块抬高 20 cm 后，双指须独立支撑整整 1 秒。`timed_eval` 另外检查这 1 秒内方块在桌面坐标系的 XYZ 范围，三个方向跨度的向量长度须在 3 mm 内，且机械臂全程未碰桌、完成时间严格小于 2 秒。训练使用模拟相机位姿；两秒速率参数仅用于仿真。保存的 actor 独立预测位移、偏航和开度。

在 `compliant` 下运行。环境依赖与上面的 MuJoCo PPO 相同。默认使用场景原始接触求解参数，`--spatial` 使用基于实测关节 FK 的观测并启用 16 次无滑移摩擦迭代。审计会对同一权重同时复测默认和 16 次迭代的结果。

```bash
python -m sim.piper_fast_grasp.timed_ppo --spatial \
  --parent outputs/pose_student/d435_cube40_ik_01/student.pt \
  --layout runs/black_cube_placement_20261211_120023_brSe/measured.json \
  --output outputs/pose_student/my_timed_run
python -m sim.piper_fast_grasp.timed_eval outputs/pose_student/my_timed_run
```

### 快速抓稳并抬高 20 cm

`Lift20Env` 使用同一 NERO 模型、25 维 pose 和关节观测、50 Hz 控制频率。物体初始高度取 reset 后静置的位置。两指与盒子的接触点都位于各自的内夹面轮廓内（容差 1.5 mm），接触法线与各自内夹面法线夹角不超过 30°。每侧合计法向力均超过 0.05 N 并连续保持 60 ms 时记录首次抓稳；成功要求仅靠双指支撑物体、抬高至少 20 cm，并在夹爪内稳定保持 0.25 s。

奖励由双指对齐进度、当前有效抬高量的增量、首次有效离桌前的时间成本（每秒 0.25）、首次双指内侧抓稳奖励 0.05、首次保持该夹持且无其他支撑并使盒子最低点离桌至少 1 cm 的奖励 0.20、成功奖励 2.25 和丢失惩罚 3 组成。抬高量除以 20 cm 并限制在 0 到 1，掉落时回收对应进度。

在仓库根目录执行。输出目录应使用新名字，防止覆盖实验结果。

```bash
source .venv-lift/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m sim.piper_fast_grasp.lift20_bench cem --seed 11 --workers 16 --parallel-eval --output outputs/lift20/my_run
python -m sim.piper_fast_grasp.demo --lift20-timing outputs/lift20/my_run/policy.json --seed 30000
```

基准提供 `script`、`cem` 和 `ppo` 三种方法。CEM 在已有几何控制器上搜索下降、闭爪、抬升和夹爪开度参数，每代 16 组候选、每组 3 个共享训练布局，按回合回报选择前 4 组。PPO 从 25 维观测学习五维动作，每 2048 步验证一次。验证门槛为成功率至少 90% 且成功回合的首次抓稳中位数不超过 1.2 秒。用 8 个固定布局选策略，最后用独立的 64 个布局评估。输出包含验证时间曲线、策略和逐回合测试数据。

### FoundationPose 与 Pose student

从仓库根目录运行。训练机的 `./.foundationpose/run` 选择独立 CUDA 环境和 NVIDIA 的模型权重。输出目录由命令新建。

```bash
./.foundationpose/run python -m sim.piper_fast_grasp.pose_student \
  --teacher outputs/lift20/ppo_vertical_gpu_05/policy.pt \
  --output outputs/pose_student/baseline
```

默认在原范围的五个相同摆位上分别用仿真真值和 FoundationPose 估计驱动冻结的策略。斜侧相机产生同步的 640 × 480 RGB 和米制深度图，仅首帧使用仿真分割掩码的最大连通区域初始化。后续用 RGB-D 跟踪，按相机外参变换到世界系。长方盒的四种等价朝向按初始摆放范围和时间连续性选择。默认以 50 Hz 仿真时钟逐步刷新位姿，推理等待期间仿真暂停。

在新输出目录运行并加上 `--train-rounds 2 --episodes-per-round 8` 可训练 student。student 从 teacher 的 actor 权重初始化，在自己访问的状态上用真值 teacher 的确定性动作做监督。训练和配对评估使用独立的随机种子。输出包括 `student.pt`、逐帧估计与真值、闭环抓取结果和 `summary.json`。评估已有权重时传入 `--student 路径/student.pt`，可用 `--eval-seed` 和 `--episodes` 选择新的摆位。

### 2026-12-14 右臂与 TopCam 重建

新场景名为 `d435-right-20261214`。原有的 `original`、`d435-right`、`d435-right-cube` 及默认选择保持不变。在仓库根目录运行第一条命令查看顶视图，第二条查看侧视图。第三条将模型和网格导出到一个尚不存在的目录，支持无窗口运行。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.topcam_scene
.venv-lift/bin/python -m sim.piper_fast_grasp.topcam_scene --camera grasp_detail
.venv-lift/bin/python -m sim.piper_fast_grasp.topcam_scene --export outputs/topcam_scene/my_export
```

用 `VerticalLift20Env(scene=SCENES["d435-right-20261214"])` 创建环境。命令行预览固定在中心摆位。导出后的 `scene.xml` 可独立加载，调用 `mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)` 和 `mujoco.mj_forward(model, data)` 恢复该姿态。仓库内的 `d435_right_20261214.xml` 是供构建器装配机械臂的场景模板。

- **相机**　世界系为右臂 `base_link`。顶视相机 `grasp_top` 对应 D435i 947522072236，参数来自 `data/calibration/reports/2026-12-14/topcam_right_2026-12-14.json`。按 `T_base_camera` 翻转光学坐标的 Y、Z 轴得到 MuJoCo 相机姿态。640 × 480 无畸变渲染与按原 K、D 去畸变且保留 K 的 RGB 图对应。侧视相机仅供观察。
- **桌面**　18:48 补采的 24 帧深度在 (−400, −18) mm 附近 120 × 190 mm 区域拟合，按标定彩色射线得到中心高约 +1.9 mm，使用出厂射线约 +5.6 mm。仿真采用水平面 Z = +2 mm。桌面边界、底座饰件和颜色均为近似，饰件不参与碰撞。高度有数毫米系统不确定性，未对整个工作空间做精度验证。
- **方块与机械臂**　采集时桌上没有方块。沿用 40 mm、圆角 3 mm、55 g 的黑色方块模型。为在顶视画面内完成垂直抬升，设定中心为 (−440, −18, 22) mm，随机范围为 X ±25 mm、Y ±45 mm、偏航 ±45°。初始关节姿态由仿真设置。七轴使用 `next_20261214_121443` 的离线拟合参数，夹爪沿用原模型。
- **核验**　12 个独立笔尖验证点的 MuJoCo 渲染中心对实拍去畸变角点的 RMS 为 1.87 px，最大 2.95 px。用 `geometry_actions(env, False, raise_height=.216)` 和种子 0 至 11 做仿真真值抓取，12 次均抬升 20 cm 并保持 0.25 s。未验证视觉策略或真机成功率。

#### TopCam 场景中的 MIT 重力补偿与 100 Hz PPO

在 5090 的仓库根目录执行。训练命令默认随机初始化，输出目录需为新目录。权重包含场景名、场景文件和 URDF 的校验值、重力补偿标志与控制频率。旧版 MIT 权重仍使用原工作区。训练和回放都需要 `next_20261214_121443/fit.json` 与本机归档的夹爪参数，路径可用 `--fit` 和 `--gripper` 指定。

```bash
run=outputs/pose_student/topcam_new_run
.venv-lift/bin/python -m sim.piper_fast_grasp.mit_ppo \
    --output "$run" --scene d435-right-20261214 --control-hz 100 \
    --seed 121448 --steps 3600000 --episodes 16 --workers 8 --validation 16 --eval-every 12
.venv-lift/bin/python -m sim.piper_fast_grasp.topcam_scene \
    --mit-policy "$run/student.pt" --seed 214000 --camera grasp_detail
.venv-lift/bin/python -m sim.piper_fast_grasp.topcam_scene \
    --mit-policy "$run/student.pt" --seed 214000 --export "$run/scene"
```

带 `--mit-policy` 时先在仿真中闭环运行一次，再按实时时间回放关节与物体位姿。无窗口导出包含带重力补偿的独立 MJCF、网格、`home` 关键帧、`rollout.npz` 和 `metrics.json`。单独加载 MJCF 可复现动力学和初始状态，控制策略在 Python 中执行。策略输入包含带偏差的初始方块位姿，未接入 RGB-D 识别。参见 [PPO 实验记录](../../docs/NERO_MIT_PPO.md) 了解本轮多阶段训练与独立复测。

**从已有 PPO 权重续训**　`--refine-ppo` 读取同一场景的策略，重新初始化价值网络和优化器。`--refine-std` 指定探索噪声的起始倍率，默认从 0.13 逐步降至 0.03。学习率也乘以该倍率。下例从 04 所选检查点对应的倍率 0.065 接续。

```bash
parent=outputs/pose_student/mit_ppo_topcam_20261214_100hz_mj410_04
.venv-lift/bin/python -m sim.piper_fast_grasp.mit_ppo \
    --output outputs/pose_student/topcam_mixed_run --refine-ppo "$parent/student.pt" \
    --scene d435-right-20261214 --control-hz 100 --pad-reward --mix-stress \
    --seed 121453 --steps 900000 --episodes 48 --workers 6 --validation 48 \
    --eval-every 6 --lr .00058 --refine-std .065
```

`--mix-stress` 在每批训练中交替使用常规回合与扰动回合。扰动复用 `StressPlant` 的起姿偏差、量化及 5 ms 指令延迟。每个验证种子在两种条件下各跑一次。`validation.jsonl` 中 `nominal_success`、`stress_success` 为各自成功率，`success` 为合计成功率。先按合计成功数选权重，同分时优先比较 2 秒内完成数。若启用 `--library`，混合采样需用当前 `mit_ppo_step.c` 对应的 MuJoCo 版本重新编译。

### 按实机顶视 D435i 适应右臂抓取

`--scene d435-right` 使用右臂基座坐标。固定相机的外参来自序列号 947522072236 的会话
`20261130_145748_0a4b39a2`。640×480 彩色流的内参来自 `live_top_20261202/intrinsics.json`。
场景保留偏心主点 (327.237, 248.857) 和双轴焦距 (605.366, 604.719)。
视觉评估默认使用这个顶视角，每仿真秒取 30 组 RGB-D，策略执行 50 步，帧间沿用最近的位姿。

盒子在 x = −0.275 ± 0.025 m、y = −0.280 ± 0.045 m、偏航 ±45° 的区域随机出现。
桌高 z = 0、桌面尺寸、接近姿态和光照是仿真假设。抓取要求双指内侧夹持、抬高 20 cm 并保持 0.25 s。
首次 FoundationPose 配准使用仿真分割掩膜。实机应用还需核对工作区和桌高、初始掩膜、夹爪观测与端到端延迟。

先执行上面的 CEM 示例，生成 `outputs/lift20/my_run/policy.json`。以下命令从保留的双倍范围 PPO 基准出发，用仿真示例初始化策略、在新场景微调 PPO，再做模拟相机闭环评估。每次实验使用新的输出目录。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.grasp_warmstart --scene d435-right \
  --resume outputs/lift20/ppo_vertical_gpu_05/policy.pt --timing outputs/lift20/my_run/policy.json \
  --output outputs/pose_student/my_d435_init
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.gpu_train --scene d435-right \
  --resume outputs/pose_student/my_d435_init/policy.pt --envs 512 --steps 5242880 \
  --output outputs/lift20/my_d435_ppo
./.foundationpose/run python -m sim.piper_fast_grasp.pose_student --scene d435-right \
  --teacher outputs/lift20/my_d435_ppo/policy.pt --episodes 32 --eval-seed 96000 \
  --output outputs/pose_student/my_d435_eval
```

### 40 mm 圆角方块抓取

新的顶视抓取场景使用 `--scene d435-right-cube`。MuJoCo 和 FoundationPose 使用同一份以米为单位、原点在中心的 `sim/assets/cube_40mm_R3/cube_40mm_R3_pose_m.obj`；同目录 STL 的单位是毫米，供打印使用。CAD 边长为 40 mm，圆角半径为 3 mm。仿真沿用 55 g 质量、原场景的摩擦和颜色，碰撞使用最多 128 个顶点的凸包。视觉使用立方体的 24 个等价朝向，并根据前一帧选取连续的四元数。 下方示例从已有方块 Teacher 继续训练。首次从长方盒迁移时，可将来源换为上一步生成的 `outputs/lift20/my_d435_ppo/policy.pt`。

```bash
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.gpu_train --scene d435-right-cube \
  --resume outputs/lift20/d435_cube40_ik_01/policy.pt --output outputs/lift20/my_cube_ik \
  --envs 256 --steps 1048576
./.foundationpose/run python -m sim.piper_fast_grasp.pose_student --scene d435-right-cube \
  --teacher outputs/lift20/my_cube_ik/policy.pt --output outputs/pose_student/my_cube \
  --train-rounds 3 --episodes-per-round 8 --train-seed 122000 --eval-seed 123000 --episodes 32
```

### 七轴末端跟踪 PPO

在局部自由空间从零训练七轴关节目标增量。每个回合从 HOME 附近启动，各关节独立扰动 ±0.035 rad。50 Hz 在线生成两个阶段，每阶段 16 拍向随机 TCP 目标匀速移动，再保持 16 拍。目标各轴在起点 ±3 cm 内，偏航在初始值 ±0.18 rad 内，夹爪保持朝下。策略只观察当前指令、跟踪误差和机械臂状态。奖励基于实测 TCP 位置、偏航、倾斜误差与动作幅度。

在仓库根目录执行。训练谱系自动读取 `outputs/tcp_tracking/` 下的实验，记录固定验证曲线和独立测试误差。回放使用测试环境 0 保存的构型和目标。

```bash
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.track_ppo --output outputs/tcp_tracking/my_run --envs 512 --updates 112
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.tracking_replay outputs/tcp_tracking/my_run
```

### 覆盖 Lift20 抓取工作范围

`tracking_domain` 在双倍摆位范围内用冻结的原策略与原 IK 测量 TCP 和关节活动范围（45 个规则摆位和 128 个随机摆位）。同一 XYZ 1 cm、偏航 0.1 rad 分区只保留一个起始构型。跟踪训练随机抽取起点，在线生成工作空间目标、桌面或抬升目标及局部移动，每拍各轴最多 8 mm，偏航最多 0.035 rad。原策略的动作不作为训练标签。额外的 `--forward-prior` 使用正向运动代价预训练的关节响应网络，PPO 学习有界的关节动作修正。该版本接回抓取上层时，按上一拍参考姿态解释上层的增量。 局部对照需要先运行上一节的跟踪训练，生成 `outputs/tcp_tracking/my_run/policy.pt`。

从仓库根目录执行，使用新的输出目录。

```bash
run=outputs/tcp_tracking/my_lift20_run
grasp=outputs/lift20/ppo_vertical_gpu_05
mkdir -p "$run"
py=.venv-lift-gpu/bin/python
"$py" -m sim.piper_fast_grasp.tracking_domain "$grasp" "$run/domain_probe.json"
"$py" -m sim.piper_fast_grasp.tracking_prior "$run/domain_probe.npz" "$run/forward_prior.pt"
"$py" -m sim.piper_fast_grasp.track_ppo --output "$run" --domain-probe "$run/domain_probe.json" --forward-prior "$run/forward_prior.pt" --envs 512 --updates 96
"$py" -m sim.piper_fast_grasp.tracking_domain "$grasp" "$run/original_100.json" --heldout
"$py" -m sim.piper_fast_grasp.tracking_domain "$grasp" "$run/local_100.json" --heldout --tracker outputs/tcp_tracking/my_run/policy.pt
"$py" -m sim.piper_fast_grasp.tracking_domain "$grasp" "$run/expanded_100.json" --heldout --tracker "$run/policy.pt"
"$py" -m sim.piper_fast_grasp.tracking_domain "$grasp" "$run/expanded_probe.json" --tracker "$run/policy.pt"
"$py" -m sim.piper_fast_grasp.tracking_path_eval "$run/original_100.npz" outputs/tcp_tracking/my_run/policy.pt "$run/policy.pt" "$run/path_comparison.json"
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.tracking_replay "$run"
```

续训可用 `--resume <父实验>/policy.pt` 代替 `--domain-probe` 和 `--forward-prior`，并指定新的输出目录。训练继承父权重和工作范围，`--updates` 指本次新增的更新次数。旧权重缺少优化器状态时，续训会重新初始化 Adam，并在配置中记录。
