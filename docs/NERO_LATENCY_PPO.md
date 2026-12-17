# 夹爪延迟与无等待抓取实验 · 2026-12-15

仅在 5090 离线训练。当前 Legion 的 P 版和默认抓取均保留。对照和候选都用加 GRIP WAIT **之前**的 v3 离线包，不代表现在真机 P 版的成功率。

## 首个候选 B

96 个独立的居中 20 × 30 cm 布局，固定 40 mm 方块，使用缓存的模拟 TopCam RGB-D 首帧 FoundationPose 注册。每个新旧配对使用相同位置、朝向、反馈包时间序列和夹爪参数。下表每格为通过次数，分母均为 96。

| 指令间隔 / 夹爪时间常数 | 旧版无推 | 候选无推 | 旧版受推 | 候选受推 |
| --- | ---: | ---: | ---: | ---: |
| 10 ms / 78 ms | 76 | 58 | 73 | 59 |
| 14 ms / 110 ms | 18 | 58 | 未测 | 未测 |
| 14 ms / 140 ms | 0 | 77 | 1 | 77 |

回放再次运行 576 个无推回合，逐例成败与首次相同，明细见 `heldB3.json`。140 ms 档新旧配对中，目标开度首次小于实测开度 2 mm 以上的时间提前 56 ms（95 对的差值中位数）。末端从低点升高 5 mm 也提前 28 ms，此时开度减小 4.50 mm（92 对）。策略主要靠提前闭爪改善空夹，未学出普遍的延后上抬。78 ms 档候选达到视觉判据 88 次，仅 58 次完整通过。其余 30 次中，27 次未持续满足双指内侧接触且无支撑，3 次压顶。接触判据失败不一定意味着掉块。

- 严格通过要求模拟指令桥确认抬高 200 mm 持续 1 秒，再冻结目标，最后 1001 个毫秒采样均有双指内侧接触且无支撑，高度至少 200 mm，位置包围盒对角线不超过 3 mm，未碰桌或压顶。丢失注册、越界和超时均计失败。
- 表中两组慢条件同时改变了指令间隔。各组另有 2 个控制周期的夹爪指令延迟，机械开合限速为 160 mm/s。估力使用历史时序和模拟反馈，视觉监测采用 30 Hz 模拟位姿加初始注册误差，另加 80–90 ms 传输延迟。首帧之后的图像跟踪误差不在这个表内。
- 受推组是相同的 16 个布局各推手腕正负 XYZ 六次。5 或 10 N，从约 0.20 或 0.44 s 开始，持续约 0.20 s，无外加力矩。两版每个条件均触发 90/96 次让位。140 ms 时触发且通过分别为 0 和 71 次。78 ms 时为 68 和 53 次。没有验证全 0–20 N 和 0–2 s。无推下也有触发，旧版三档均 1 次，新版依次 1、1、3 次。
- 在同一 100 Hz 下额外跑**逐帧** FoundationPose 与基础 Student，不含推力、V7 或模拟收包抖动。6 个 fresh 布局上，78 ms 时旧版 5/6、新版 4/6，140 ms 时旧版 0/6、新版 3/6。新版在 140 ms 时有 5 次达到视觉判据，其中 2 次没有持续满足内侧接触。小样本仅用于复查。
- 另用 C 采样器对 95 个注册成功的测试布局各抽 4 组训练分布时序（含标称），原任务成功数 123/380 → 244/380。未注册的 1 个布局没有用于此项。这个检查没有接入 V7，也没有额外冻结后的检查。

## 训练和选型

1. 从 `topcam_center_20x30_02/fit/student.pt` 初始化。保持 12→64→64→5、原观测、动作、IK、原有抬升反馈、MIT 增益、奖励函数、夹爪指令约束不变。没有新增等待、延迟放行或接触阈值。只在离线仿真中切换基础网络权重，V7 与 aug05c3 估力器保持原样，部署包的基座哈希校验未改。
2. MuJoCo 4.1.0 以 1 ms 积分，CPU 并行接触及 IK，5090 做优化与视觉推理。指令频率从 60–100 Hz 采样后取整到 10–17 ms，夹爪时间常数 60–160 ms，延迟 1–5 步，开合限速 100–180 mm/s，视觉延迟 60–150 ms。每回合固定一组。控制器仍按 100 Hz 限制单步夹爪命令。注册后基础策略锁定 XY 和朝向，后续视觉延迟主要影响监测。
3. 常规逐步 PPO 的 A 组运行 968523 步，固定慢档初筛仍为 0/16。B 组改为回合级参数空间探索，针对已有网络的开度、运动和高度权重及输出偏置，成对采样 7 维高斯扰动，用原整回合回报和 PPO 裁剪目标更新。每四个种子有一个固定慢档，其余按随机分布采样。扰动折入原网络参数，部署时无额外计算。此处探索方式也有变化，不能单独归因于延迟随机化。
4. B 组训练 920774 步，选用 385825 步的 `trialB/ppo_030.pt`。使用训练集 384 个布局的 FoundationPose 注册缓存，先用教师访问的状态，再加入 Student 自己访问的状态做 DAgger。两阶段累计 180606 对观测，各训练 6 轮。用验证集前 24 个布局的闭环稳持结果选 `fitB/dagger_student.pt`。未用测试布局更新权重。
5. 额外训练中曾有采样进程在 MuJoCo 前向计算处异常退出，未用中断产生的权重。原生库现在将积分与前向计算放在同一次调用中，进程池改为在子进程异常时向主进程报错。H 组重复 F 组的种子和学习参数，前 38 轮训练记录逐行一致，第 35 轮权重文件 SHA256 一致，最终完成 75 轮、909027 步。这次未再崩溃，无法据此断定底层原因。接触验证另用 Python Plant 独立运行。

## 追加微调 H

从 B 第 30 轮重启逐步 PPO，增加标称档采样，使用第 70 轮再蒸馏，两个阶段共 182617 对观测。24 个验证布局中，B 和 H 的严格通过数在 78 ms 为 20 和 19，在 110 ms 为 14 和 17，在 140 ms 为 20 和 22。H 是看过 B 测试结果后追加的探索性比较，沿用同一批测试布局，没有新的盲测集。

H 在 96 个无推测试布局的三档结果为 55、59、74 次通过。受推 78 ms 和 140 ms 分别通过 63 和 76 次，均触发让位 90 次。C 采样器的混合时序结果为 250/380。100 Hz 逐帧 FoundationPose 测试 78 ms 为 4/6，140 ms 为 5/6。H 没有解决标称条件退步，保留 B、H 做离线比较，两者都不替换部署版本。

测试覆盖原生积分与限速、策略导出、PPO、蒸馏和 MIT Student，46 项通过。6 项依赖 pyAgxArm 的硬件桥测试跳过。未启动相机或机器人。

## 文件

本机目录为 `outputs/pose_student/latency_09/`。只保留离线候选，未更换 TUI 或指定上线权重。

- 基础 Student SHA256 为 `0cd793f3566225bca8e64fffba1ea7b7f8cfa8d9d649631a6dd9354127e3113d`。
- 候选 `fitB/dagger_student.pt` SHA256 为 `09b5fb97ee57f50175afc44085b397479a698d918894ec010718b9af3f2343ac`。
- 候选 `fitH2/dagger_student.pt` SHA256 为 `b62651ac56595134a47fdcc872a9de10bb11a66bb022ca8136cd8f1c6b5f6d67`。对应 `trialH/config.json`、`fitH2/validation.json`、`valH.json`、`heldH.json`、`pushH.json`。
- `trialB/{config.json,train.jsonl,val.jsonl}`、`fitB/validation.json`、`valB.json` 是训练与筛选记录。
- `heldB2.json`、`heldB3.json`、`pushB2.json`、`mixed.json`、`mixedH.json` 和 `vision_{old,B,H}_{78,140}/trials.json` 为测试记录。
- 逐帧测试通过 `mit_fp_vision` 的 `--predict --residual --split fresh --count 6 --delayed --jaw-ms 140` 等参数运行。`--residual` 用于验证跟踪预测残差。

## 离线复现

下列命令在 5090 的 compliant 根目录执行。使用单独的 run 名称，训练程序会拒绝覆盖同名目录。依赖本地权重、注册缓存、拟合文件、GPU 版 PyTorch 和 SciPy。当前 GPU 虚拟环境从 `$x/deps` 加载同机 SciPy。

```bash
x=outputs/pose_student/latency_09
gpu=.venv-lift-gpu/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:.foundationpose/tools:$x/deps
mj=$(dirname "$("$gpu" -c 'import mujoco; print(mujoco.__file__)')")
.foundationpose/env/bin/x86_64-conda-linux-gnu-gcc -O3 -shared -fPIC sim/piper_fast_grasp/mit_ppo_step.c \
  -I"$mj/include" -Wl,-rpath,"$mj" "$mj"/libmujoco.so.4.1.0 -lm -o "$x/latency.so"
"$gpu" -m sim.piper_fast_grasp.latency_ppo repeatB --explore --iters 65 --batch 64 --every 5 --seed 9402
"$gpu" -m sim.piper_fast_grasp.latency_distill repeatFitB "$x/repeatB/ppo_030.pt" --workers 12
"$gpu" -m sim.piper_fast_grasp.latency_ppo repeatH --source "$x/repeatB/ppo_030.pt" \
  --lr .000029 --balance --noise .52 --seed 9405 --iters 75 --every 5 --workers 14
"$gpu" -m sim.piper_fast_grasp.latency_distill repeatFitH "$x/repeatH/ppo_070.pt" --workers 12
MIT_PPO_STEP="$x/latency.so" .venv-lift/bin/python -m pytest -q tests/test_latency_ppo.py \
  tests/test_mit_ppo.py tests/test_mit_fp_distill.py tests/test_mit_student.py
```

在旧版离线包运行模拟 RPC，所有路径均指向本机文件。

```bash
repo=$PWD
data=$repo/outputs/pose_student
run=$data/latency_09
cd outputs/legion_live_08_20261215/v3/outputs/topcam_fp_compliant_08_100hz
export PYTHONPATH=.:$repo/.foundationpose/tools:$repo/scripts/topcam_v8
audit=("$repo"/.venv-lift/bin/python "$repo"/scripts/topcam_v8/latency_audit.py \
  "$data"/legion_observer_08 "$data"/topcam_center_20x30_01/poses/test.json)
"${audit[@]}" "$run"/repeat_clean.json "$run"/fitB/dagger_student.pt --count 96
"${audit[@]}" "$run"/repeat_push.json "$run"/fitB/dagger_student.pt --mode push --count 16
```
