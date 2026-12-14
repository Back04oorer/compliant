# TopCam 100 Hz PPO 的 FoundationPose 蒸馏

2026-12-14，5090。结果来自 MuJoCo 4.1.0 和 RTX 5090。真机运动、在线权重和驱动均未切换。

## Teacher 与 student

- 冻结前一次 [06 配对复核](NERO_MIT_PPO.md#topcam-续训与扰动复核)的 `06/paired/student.pt`，用作 teacher。它用初始方块真值 XY 和偏航角，以及关节、夹爪与历史状态产生五维动作。生成标签时不再添加 0–10 mm 的人工偏差。
- [视觉采样](../sim/piper_fast_grasp/mit_fp_vision.py)使用重建场景的 640 × 480 理想针孔 RGB-D、黑块搜索、FoundationPose 配准和一次跟踪。掩码从 RGB-D 提取。静止起点使用单帧候选，省去实机连续三帧稳定等待。每个摆位缓存第一帧跟踪成功的位姿，供同一起点重放。未用仿真分割 ID 或真值填补识别失败。
- [蒸馏](../sim/piper_fast_grasp/mit_fp_distill.py)从 teacher 权重初始化 student。在同一个实测关节和开度状态上分别构造两套 12 维输入。student 用 FoundationPose 的起始 XY 和朝向，监督标签由 teacher 用真值生成。两边均按原 PPO 接口锁存起始目标，后续根据机器人反馈更新速度和高度历史。学习对象是抓取控制策略，FoundationPose 参数固定。
- 保留 MIT 重力补偿、七轴 121443 辨识参数、原夹爪映射、100 Hz IK 和 1 kHz 物理步。第一轮用 teacher 轨迹的 81,214 对样本，第二轮由 student 走出新状态，teacher 再标注 81,427 对。每轮在累计样本上优化 10 轮。按验证通过数、碰桌、顶压和动作误差选模。

训练、验证、测试分别从 310000、311000、312000 开始。配准通过 358/384、58/64 和 90/96。首轮和 DAgger 在 64 个验证摆位通过 44 和 45 次，选第二轮。另用 313000 起的 48 个新摆位复核修改后的跟踪流程。

## 只比较策略输入

这组使用缓存的起始位姿，按仿真物理接触和稳持判定，不要求后续每帧识别成功。识别失败计入分母。96 个摆位中，teacher 用真值通过 83 个，原 PPO 直接用 FoundationPose 通过 80 个，蒸馏 student 用 FoundationPose 通过 79 个。三者碰桌均为 0，顶压分别为 1、0、0。

在 90 个可配准摆位的 19,870 个 teacher 状态上，原 PPO 直接改用视觉输入时，XYZ 动作逐分量平均绝对误差为 0.0880 mm，偏航为 0.000688 rad。蒸馏后分别为 0.0319 mm 和 0.000361 rad。这是策略动作与 teacher 的偏差，无法用来推断真实末端定位精度。

## 逐帧闭环复核

用 [StudentTrial](../sim/piper_fast_grasp/mit_trial_eval.py) 按 100 Hz 闭环驱动，30 Hz 重新渲染并运行 FoundationPose。以初始配准后的一次跟踪作为启动输入。跟踪丢失时保留最后的目标和最后一次验证过的跟踪状态，超时中断。视觉连续 1 秒抬高 20 cm、位置变化范围不超过 3 mm 后固定最后一条指令，再保持 1 秒。最终用仿真 1 kHz 数据核实双指有效接触、高度、稳持、碰桌和顶压。表中时间只统计通过组，视觉达标时间不含额外 1 秒复核。

原跟踪算法只从上一帧估计开始细化。两个策略各有 90/96 组启动，全在快速抬升时因深度不匹配持续超过 150 ms 中断。首次深度失败的仿真时间中位数为 0.74 秒。

仿真新增可选的运动预测。夹爪宽度在 35–45 mm 且正在向上移动时，由两帧关节反馈做正运动学，将夹爪位移换算到相机坐标系，作为 FoundationPose 的细化初值。宽度条件只用于视觉预测。快速抬升期间相邻帧可以相距超过 35 mm，故此时把原始帧间跳变检查改为相对预测坐标的 35 mm 残差检查。仍要求当前 RGB-D 通过深度校验。预测坐标不会单独提交给策略或用于判定成功。仅用预测初值、沿用原始跳变检查的 12 组验证中，有 5 组触发了跳变检查导致的超时。

| 同样使用运动预测与 FoundationPose | 启动 | 视觉达标 | 物理复核通过 | 抬升 20 cm 中位数 | 视觉达标中位数 |
|---|---:|---:|---:|---:|---:|
| 原 PPO，312000–312095 | 90/96 | 90 | 80 | 0.917 s | 2.04 s |
| 蒸馏 student，312000–312095 | 90/96 | 89 | 79 | 0.917 s | 2.04 s |
| 原 PPO，313000–313047 | 45/48 | 44 | 37 | 0.896 s | 2.04 s |
| 蒸馏 student，313000–313047 | 45/48 | 44 | 38 | 0.895 s | 2.04 s |

两者合计均为 **117/144**，113 组同时通过，各自另有 4 组通过。两者抬升和视觉达标中位数都是 0.910 s 和 2.04 s，碰桌和顶压都为 0。student 的 27 组未通过包含初始检测或注册失败 9 组、回合超时 2 组、视觉达标后追加保持时未持续满足双指有效接触 16 组。仅凭视觉抬升会高估抓取成功率。

第一批 96 组用于发现跟踪问题，跟踪修正后才运行第二批 48 组。没有观察到蒸馏提高整体成功率。视觉模型运行在无真实传感器噪声的仿真图像上，首批测试的起始 XY 误差中位数仅 0.246 mm。控制和视觉按仿真时间调度，未模拟实际采集、推理、网络和回执的墙钟延迟。运动预测要求关节反馈与图像同步，尚未在 Legion 实测。

## 文件及复现

5090 的 `outputs/pose_student/topcam_fp_06_distill_01/` 下，`poses/` 保存配准结果，`fit/student.pt` 是选中的 student，SHA-256 为 `3dd867220152a9bf45f9b68d27d63f3660d44401d592f2de7e0ee3110deea72d`。训练、动作误差和全程汇总分别见 `fit/results.json`、`actions.json` 和 `verification.json`。逐帧记录保存在 `live_*`、`motion_*` 和 `fresh_*` 的 `trials.json`。只在 5090 上生成了 student。没有把它设成真机默认策略。

在 5090 仓库根目录执行以下命令。使用新的输出目录。依赖本机的 FoundationPose、辨识文件、夹爪标定和 06 配对权重。

```bash
export PYTHONPATH=.:.foundationpose/tools OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=outputs/pose_student/topcam_fp_06_repeat
teacher=outputs/pose_student/mit_ppo_topcam_20261214_100hz_mj410_06/paired/student.pt
vision=(.foundationpose/run python -m sim.piper_fast_grasp.mit_fp_vision)
"${vision[@]}" "$out/poses"
.venv-lift/bin/python -m sim.piper_fast_grasp.mit_fp_distill "$out/poses" "$out/fit"
for name in direct student; do
    checkpoint="$teacher"
    if [[ "$name" == student ]]; then checkpoint="$out/fit/student.pt"; fi
    "${vision[@]}" "$out/live_$name" --evaluate "$checkpoint"
    "${vision[@]}" "$out/motion_$name" --evaluate "$checkpoint" --predict --residual
    "${vision[@]}" "$out/fresh_$name" --evaluate "$checkpoint" --predict --residual --split fresh
done
```
