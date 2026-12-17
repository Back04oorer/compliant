# J 连续柔顺策略 · 2026-12-15

## 机制

旧 J 的 `TransitResponse` 先判断是否受推，再决定让位、回撤和何时切回抓取。`residual_ppo` 只用已经介入的片段优化动作。18:09 的第 72 条回执中关节采样间隔 30.599 ms，超过旧估力器 25 ms 的有效间隔，且仍在让位恢复期，下一步被中止。

新 J 保留时序版抓取 Student、MIT 增益和 Legion 估力网络。估力网络用最近五个关节样本和无外力参考模型的偏差给出 XYZ 和置信度。用置信度连续加权，不做二值判定。最近三次和更早九次估力的均值、幅值，以及当前任务状态和抓取动作组成 16 维特征。参数空间 PPO 学习 4 × 16 个权重，每一步输出 XYZ 和夹爪开度修正。没有受推标签输入，没有按时间切换动作，没有固定回撤轨迹。历史长度、特征和动作尺度由工程实现，基础策略和估力网络冻结。

- 去掉 0.65 置信度开关、方向点积和力幅值开关、开度和高度开关、230 步窗口、24–34 步持续、虚拟弹簧和手写回撤。取消让位专属的 J6 目标余量。
- 去掉 0.75 s 累计时限、65 mm 位移中止、25 ms 估力窗口中止、连续无效估力中止及让位期间单独的视觉中止。短时视觉缺失按抓取共用逻辑处理。R 放开回位、S 暂停、200 ms 视觉上限和遮挡缓存沿用原配置。
- 保留正常指令链路和抓取条件，包括当前关节样本新鲜度 50 ms、策略周期 150 ms、指令回执、关节与工作区限位、空夹上抬检查和抓取结果验收。50 ms 指当前样本的年龄，两个历史样本相隔 30.6 ms 不再触发柔顺中止。

## 复核

在 5090 用 MuJoCo Warp 训练。每组三份环境使用相同起始状态，两份策略参数作相反扰动，第三份用无推基础抓取轨迹做奖励参考。包含无推，以及世界坐标下的手腕随机 XYZ 推力，0–20 N，持续至多 2 s。第一轮偏向抓稳，第二轮增加沿外力方向的动作奖励。每轮从零修正开始。场景初值来自旧状态库中第 0 步的记录，训练全程使用 J 的基础抓取权重。

CPU 闭环检查使用历史指令周期、模拟关节采样延迟、76 ms 夹爪响应、缓存的 FoundationPose 首帧注册和随后延迟 80 ms 的模拟位姿。对照为相同代码下的零修正。验收要求抬高至少 200 mm 保持 1 s，再固定指令复核双指接触与位置稳定。另用 18:01 到 18:10 的五段历史记录做开环推理回放，保留原回执驱动参考模型。回放不预测真机抓取结果。

## 复现训练和测试

以下命令在 5090 仓库根目录运行。使用新的输出目录。构建器沿用 `scripts/topcam_v10` 的 J 版归档、模型、菜单快照与校验值，在独立目录生成新版。组装后按 J 版的方法链接 data、sim/assets 和 config，再在包内运行回放。本地测试不会访问相机或机械臂。

```bash
repo=$PWD
out=$repo/outputs/pose_student/continuous_11
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  export PYTHONPATH="$repo/.venv-lift-gpu/lib/python3.14/site-packages:$repo/.venv-lift/sim-packages:$repo"
  .venv-lift-gpu/bin/python -m sim.piper_fast_grasp.continuous_ppo "$out/retrain" --pairs 288 --iters 12 --horizon 440 --softness 1.5
)
.venv-lift/bin/python -m pytest -q tests/test_continuous_policy.py tests/test_timing_ppo.py tests/test_legion_observer.py
.venv-lift/bin/python scripts/topcam_v11/build.py "$out/rebuild" "$out/soft/ppo_012.pt"
cd "$out/rebuild/outputs/topcam_fp_continuous_11_100hz"
ln -s "$repo/data" data
ln -s "$repo/sim/assets" sim/assets
ln -s "$repo/outputs/legion_live_08_20261215/v3/outputs/topcam_fp_compliant_08_100hz/config" config
export PYTHONPATH=.:$repo/.foundationpose/tools
"$repo/.venv-lift/bin/python" "$repo/scripts/topcam_v11/replay.py" "$out/legion_replay.jsonl.gz"
"$repo/.venv-lift/bin/python" "$repo/scripts/topcam_v11/paired.py" "$out/rebuild/paired.json" 36 24
```

## 结果与版本

5090 第一轮 `first` 每次更新用 384 对仿真，16 次更新。第二轮 `soft` 用 288 对，12 次更新，柔顺动作损失权重 1.5。两轮都使用 440 步的训练回合。第二轮最后一组权重 `outputs/pose_student/continuous_11/soft/ppo_012.pt` 的 SHA256 为 `5506f95a7524e20bdaaacec1f8d47ad99e105c1e11eefd350a64f7d6dee870f0`。GPU 固定验证组合中受推 122/230，关闭修正 124/230。受推轨迹与无推轨迹的差值沿力方向平均为 18.84 和 17.83 mm，包含关节本身的被动位移。

独立 CPU 检查取 618024–618059 共 36 个布局。每个布局使用相同的历史时序对照，推力为 ±X、±Y、±Z 方向的 2、5、10、14、18 或 20 N，起推时间约 0.20、0.43 或 0.70 s。时长是计划时长。提前结束的回合也计入通过率分母。下表最后一列为两版均覆盖整个施力时段的配对轨迹，取该时段各采样点的平均位置差，再对配对取平均。

| 计划推力时长 | 关闭修正 | 连续 PPO | 额外顺力位移与有效对数 |
| --- | ---: | ---: | ---: |
| 0 | 36/36 | 36/36 | — |
| 196 ms | 30/36 | 29/36 | 0.14 mm，36 对 |
| 1008 ms | 18/36 | 17/36 | 1.59 mm，28 对 |
| 2002 ms | 17/36 | 16/36 | 1.10 mm，20 对 |

主动让位幅度仍小，受推抓取率未提高。不能据此推断真机成功率。18:09 历史回放中最大 XYZ 指令修正为 0.675 mm，最后一条回执后仍可推理。五轮历史数据均走完，未实际发送指令。原始本地对照结果在 `outputs/pose_student/continuous_11/release/paired.json`。

Legion J 使用独立目录 `outputs/topcam_fp_continuous_11_100hz`，菜单显示“连续 PPO 版”，窗口显示 `J CONTINUOUS`。新开菜单才会载入。K 记录 XYZ 指令修正的峰值，无离散的让位步数。保留原 J 包与历史记录。[新版清单](../config/candidates/legion-topcam-continuous-11.sha256) 共 276 项，摘要前缀 `710315c1`，菜单摘要前缀 `a939086f`。切换前文件备份在 Legion 的 `~/Brian/.backups/topcam-timing-10-20261215/continuous-release-v2/before`。5090 与 Legion 分别基于 b99fb2fc70b2 和 badf0c571c07 的工作区，自动同步暂停。Legion 离线验证含 37 项菜单、32 项回位和指令、13 项视觉测试，以及模拟桥接、临时 MCAP 和控制器回放。未做真机试验。
