# 夹爪时序再训练与受推复测 · 2026-12-15

**保留为离线候选，暂不替换 Legion P。** 在 5090 上继续优化[上一轮 B](NERO_LATENCY_PPO.md)。标称无推和短推恢复明显改善，140 ms 慢夹爪加短推仍比 B 少通过 7 次。长推时现有实验限制通常会结束任务。全程未操作硬件。

## 两次空夹与时序拟合

本地记录为 `outputs/legion_live_08_20261215/jaw_trials.jsonl.gz`。用已接受的目标开度、输入开度和单调时钟拟合从指令到反馈的有效响应。按 1 ms 积分，开度限速 160 mm/s，一阶响应叠加时延。只拟合首次收至 43 mm 以前的自由行程。估计已包含通信、机械和采样的综合影响，不能把时延解释成纯机械参数。

| P 记录 | 接受步数 | 平均指令频率 | 时间常数 / 额外延迟 | 拟合前 → 后的开度均方根误差 | 实测首次请求上抬时开度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15:35:28 | 85 | 72.0 Hz | 76 / 14 ms | 0.905 → 0.258 mm | 48.156 mm |
| 15:37:01 | 81 | 69.4 Hz | 76 / 16 ms | 0.832 → 0.303 mm | 47.890 mm |

原参考值为 78 ms 加两拍。允许误差增加 0.1 mm 时，两参数之和分别可在 84–96 ms 和 86–96 ms 间变化。另五次成功的 C 记录对应时间常数 62–72 ms。两次失败样本不足以覆盖真实变化。

首次上抬请求按开度小于 60 mm 后首次正 Z 动作统计，仅用于诊断。在两次 P 首帧估计的 XY 和朝向处摆放仿真方块，原版在请求时开度为 49.76、49.74 mm，新版为 41.32、41.58 mm。新版末端实际上升 5 mm 时为 38.63、38.45 mm。两次新版均通过，但原版仿真只复现了第二次空夹。真实方块位姿、摩擦和受力未知，无法凭此认定现场问题已解决。

## 只更新基础网络权重

- 保留 12→64→64→5、观测、动作、IK、原抬升反馈、奖励、MIT Kp/Kd、V7 和 aug05c3 估力器。训练更新基础抓取 Student。v3 离线包模拟原先无等待的 P 路径，未加入等待或放行规则，未改变当前带等待的 P 或 TUI。
- `timing_ppo` 的训练档覆盖 100 Hz 标称、固定 14 ms 近似拟合、110 / 140 ms 慢档和随机延迟。用历史关节包年龄对关节位置插值。先尝试仅调 Z、再联合调位置与夹爪。GPU 做优化、蒸馏和视觉推理，CPU 做 MuJoCo 与 IK。
- `timing_search` 取 192 个训练布局共 39,374 个状态，叠加扰动后把 B 蒸馏到每层 59 个单元。每层剩余 5 个单元用开度、高度、垂直速度与历史最低高度初始化。人工选择搜索方向和训练集试扫后的起始系数，最终只有普通网络权重。没有增加运行时特征、分段或阈值。
- `curve5` 在此基础上跑了 906,677 步成对参数扰动 PPO，`ranked6` 另跑了 796,680 步交叉熵搜索。按 24 个验证布局 × 4 档无等待闭环筛选，`ppo_000 / 010 / 055` 通过 87 / 79 / 84 次，`net_05 / 10` 通过 83 / 82 次。选择额外 PPO 更新前的蒸馏加权重搜索结果。训练得分提高没有转化为更好的完整闭环表现。
- 选定文件为 `outputs/pose_student/timing_10/curve5/ppo_000.pt`，SHA256 为 `140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962`。该批旧导出器统一标为 PPO，步数为 0。已改进后续导出的训练来源字段，用 `warm4/init.pt`、`basis.npy` 和 `curve5/config.json` 重新生成，六个权重和偏置张量逐项完全相等。保留原始受测文件及其哈希。

## 无推与短推

40 mm 方块，居中 20 × 30 cm。每格分母 96，顺序为原版 / 上一轮 B / 本轮。新布局种子 618000–618095，旧布局 312000–312095。旧布局已在上一轮看过，仅作复测。首帧注册失败计失败。

| 夹爪与指令时序 | 新布局无推 | 旧布局无推 | 新布局短推 | 旧布局短推 |
| --- | ---: | ---: | ---: | ---: |
| P 时序回放，76 ms | 89 / 71 / **94** | 72 / 61 / **83** | 92 / 54 / **89** | 79 / 67 / **84** |
| 标称 10 ms，78 ms | 87 / 62 / **90** | 76 / 58 / **85** | 75 / 44 / **91** | 73 / 59 / **83** |
| 14 ms，110 ms | 11 / 63 / **90** | 18 / 58 / **82** | 未测 | 未测 |
| 14 ms，140 ms | 1 / 86 / **86** | 0 / 77 / **81** | 0 / 86 / **79** | 1 / 77 / **77** |

- P 回放按布局交替使用两个记录的指令间隔和关节反馈年龄。夹爪采用约一拍额外延迟。超过记录末尾后循环使用时序，不回放实际动作。其他档使用两拍延迟。110 和 140 ms 是压力测试，同时改变了周期。
- 使用模拟 RGB-D 首帧 FoundationPose 注册。后续 30 Hz 监测使用仿真位姿加初始位置误差和 80–90 ms 延迟。基础策略锁定首帧 XY 和朝向。判定要求指令桥确认抬升 200 mm 持续 1 秒，冻结目标后最后 1001 个毫秒采样保持双指内侧接触，无外部支撑，抬升至少 200 mm，位置包围盒对角线不超过 3 mm，全程未碰桌或压顶。
- 新布局标称档相对原版，开始收爪的配对中位数提前 40 ms，末端实际从低点上升 5 mm 晚 30 ms，此时开度小 2.41 mm。前一项有 96 对，后两项有 93 对。标称成功回合从启动到视觉确认的中位时间从 2.82 s 到 3.02 s。P 回放为 2.99 s 到 3.06 s。
- 两批新版无推误触发分别为 P 档 3/192、标称 2/192、110 ms 5/192、140 ms 7/192。标称档 B 有 59 次达到视觉判据但未持续满足接触条件，本轮降到 1 次。140 ms 加短推本轮仍有 21 次此类失败。
- 另用 12 个布局逐帧渲染 RGB-D 并运行 FoundationPose，固定 100 Hz，无 V7、推力和收包抖动。原版 78 / 140 ms 分别通过 11 / 0 次，新版均通过 11 次。新版失败均为种子 314006 的视觉更新超时。

## 是否顺力让开后抓稳

短推每批取前 16 个位置，手腕沿 ±X、±Y、±Z 分别施力，无附加力矩。5 或 10 N，从约 0.20 或 0.44 s 开始，持续约 0.20 s。共 32 个位置 × 6 个方向。相同位置重复施力，不能视为 192 个独立位置。

P 时序回放 192 次中 173 次抓稳，185 次受力期间触发让位，其中 167 次抓稳。另有 6 次未触发也抓稳。逐次按相同位置和时序配对无推轨迹，取撤力时两条指尖中心轨迹之差在施力方向的投影。176 次投影为正，中位数 23.0 mm。**155/192 同时满足受力期间触发、撤力时投影为正和最终抓稳**。正投影只要求大于零，未设最低让位距离。该量包括机械形变和原任务运动暂停的影响，不能单独归因于策略。

| 推力方向 | +X | −X | +Y | −Y | +Z | −Z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 撤力时顺力偏移中位数，mm | 39.7 | 22.3 | 7.7 | 46.8 | 28.5 | 13.8 |
| 投影为正，每方向 32 次 | 32 | 31 | 21 | 32 | 32 | 28 |
| 触发、顺力偏移且抓稳 | 28 | 29 | 19 | 26 | 28 | 25 |

5 N 与 10 N 组分别为 21.6、28.1 mm，所用布局不同。+Y 较弱，需要单独检查。P 时序下总抓稳次数仅比原版多 2 次，尚不能确认该场景有稳定提升。

## 延长推力后的问题

在新布局前 24 个位置追加测试。每种时长 6 个位置，正负三个轴 × 2、5、10、14、18、20 N，共 36 次。起始约 0.20、0.44 或 0.70 s，同一组合在各模型间配对。不同计划时长使用不同位置，每个组合只测一次。提前停止会缩短实际施力。

| 计划时长 | 原版抓稳 | B 抓稳 | 本轮抓稳 | 本轮触发让位 | 触发且抓稳 | 本轮实际施力中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 s | 33 | 16 | 32 | 31 | 27 | 104 ms |
| 0.5 s | 5 | 3 | 5 | 28 | 1 | 508 ms |
| 1.0 s | 5 | 3 | 2 | 33 | 0 | 846 ms |
| 2.0 s | 2 | 1 | 1 | 34 | 0 | 836 ms |

本轮 144 次中 97 次触发已有的响应限制，其中 96 次已达到累计让位 0.75 s，另 1 次在 445 ms 触及 65 mm 位移限制。累计让位包含撤力后的恢复时间。计划 1–2 s 的 3 次抓稳都没有触发让位。原版和 B 在这两组触发后也无成功。保留两项限制，不将长推计为已解决。下一步优先在离线环境核查持续受力与撤力恢复时长，以及 +Y 偏移不足。

## 本地复核

目录为 `outputs/pose_student/timing_10/`。以下命令在 5090 的 compliant 根目录执行，使用本机既有的校准文件、无等待包、注册缓存、`latency.so` 及训练环境。复训使用新目录名。环境准备见[上一轮记录](NERO_LATENCY_PPO.md)。

```bash
z=outputs/pose_student/timing_10
x=outputs/pose_student/latency_09
gpu=.venv-lift-gpu/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:.foundationpose/tools:$x/deps
.venv-lift/bin/python -m sim.piper_fast_grasp.timing_fit
"$gpu" -m sim.piper_fast_grasp.timing_ppo repeatZ --workers 16 --iters 60 --pairs 30 --noise .8
"$gpu" -m sim.piper_fast_grasp.timing_search repeatWarm --explorer "$z/repeatZ/ppo_020.pt"
"$gpu" -m sim.piper_fast_grasp.timing_ppo repeatCurve --workers 16 --iters 62 --pairs 30 \
  --align --jaw --noise .34 --seed 1025 --source "$z/repeatWarm/init.pt" --curved
"$gpu" -m sim.piper_fast_grasp.timing_select repeatRank --source "$z/repeatCurve/ppo_000.pt" --workers 15
.venv-lift/bin/python scripts/topcam_v8/timing_report.py
MIT_PPO_STEP="$x/latency.so" .venv-lift/bin/python -m pytest -q tests/test_timing_ppo.py \
  tests/test_latency_ppo.py tests/test_mit_ppo.py tests/test_mit_fp_distill.py \
  tests/test_mit_student.py tests/test_legion_observer.py
```

汇总脚本读取本轮固定受测文件，校验缓存、模型哈希、时序、配对和样本数，写出 `selected.json`。新布局结果为 `control.json`、`newclean.json`、`pushed3.json`。旧布局使用上一轮 `heldB3.json`、`pushB2.json` 和本轮 `repeat2.json`、`repeatPush.json`、`oldtiming.json`、`oldpushclock.json`。位移轨迹在 `motionNew.json`、`motionOld.json`，长推在 `extended.json`。两次空夹近似布局在 `trace.json`，逐帧在 `vision_{orig,curve5}_{78,140}/trials.json`。

以下命令可独立重跑新布局的短推和位移测量。把最后一行选项换为 `--count 24 --mode sweep` 可测四种时长。

```bash
repo=$PWD
data=$repo/outputs/pose_student
run=$data/timing_10
cd outputs/legion_live_08_20261215/v3/outputs/topcam_fp_compliant_08_100hz
export PYTHONPATH=.:$repo/.foundationpose/tools:$repo/scripts/topcam_v8
"$repo/.venv-lift/bin/python" "$repo/scripts/topcam_v8/latency_audit.py" \
  "$data/legion_observer_08" "$run/poses/unseen.json" "$run/check_motion.json" \
  "$run/curve5/ppo_000.pt" --timing "$run/fit.json" --workers 8 --skip-base \
  --count 16 --mode both --only-timing --tip-path
```

部分 MuJoCo 原生进程曾异常退出，底层原因未定位。训练保留原批次重试，回放只重试未返回的任务。未完成的 `pushed.json`、`pushed2.json`、`repeat.json`、`vrank.json` 均未纳入汇总。前三份中已完成的 832、256、224 条与相应完整重跑结果逐字段一致。位移复测重跑 224 条，步数、触发和成败与原结果一致。59 项测试通过，6 项依赖 pyAgxArm 的硬件桥测试跳过。
