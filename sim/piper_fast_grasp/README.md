# PiPER 桌面快速抓取

在训练机当前菜单运行 `fuck → t → 9` 可重放一次脚本抓取，在 `outputs/fast_grasp/preview.mp4` 查看顶视和抓取近景。该入口只运行 MuJoCo。几何脚本读取盒子初始位姿，用于验证物理接触和奖励。

环境在内存中派生自 `outputs/plug_sim/plug_physics_v29`。需要这份重建里的 `mujoco/physics_nominal.xml`、配套网格和纹理、`camera_alignment.json`。沿用桌面高度、背景、右臂、对称滑动手指、顶视相机安装位姿和执行器力矩上限。抓取目标为 48 × 30 × 36 mm、55 g 的自由刚体盒子，随机化初始 XY 与偏航。

**手臂已有空载标定。** 2026-11-14 的右臂 Soft3 标定使用前十段空夹爪录制，拟合了六关节的有效刚度、阻尼、重力补偿、关节摩擦和力矩偏置。在相同十段录制各自留出的后段，六关节汇总角度 RMSE 为 0.781°。盒子与指尖的摩擦、夹持力及滑移仍缺少实测验证。训练机上的参数和报告分别位于 `config/soft3_sim_alignment.empty_gripper_20261114.json` 和 `outputs/plug_sim/soft3_calibration_12_20261114/closed_loop/report.json`。

**当前抓取演示使用手设阻抗。** `t → 9` 的手臂跟踪使用 `env.py` 中的 Kp、Kd 和 MuJoCo 动力学偏置补偿。上述 0.781° 只适用于原 Soft3 标定回放。训练机上的 `scripts/evaluate_calibrated_plug.py` 展示了如何加载完整标定参数并按当前姿态计算重力。

## 在容器里运行

```bash
docker exec -w /opt/piper piper-control /opt/piper-plug-retry/bin/python -m sim.piper_fast_grasp.demo --episodes 12 --video outputs/fast_grasp/preview.mp4
docker exec -w /opt/piper piper-control /opt/piper-plug-retry/bin/python -m sim.piper_fast_grasp.demo --episodes 5 --open-jaws
docker exec -w /opt/piper piper-control /opt/piper-plug-retry/bin/python -m sim.piper_fast_grasp.train --steps 16384 --seed 3 --eval-episodes 12
```

## 实时训练页面

在项目根目录运行 `python3 -m sim.piper_compliance.dashboard`，打开 `http://127.0.0.1:8765/fast-grasp/`。训练机也通过已有实验看板提供同一路径。页面从 `outputs/fast_grasp/live_session.json` 读取本轮和来源目录，显示两组环境 0 的真实仿真画面、最近 100 个完整回合的统计、每 32 回合的趋势、确定性留出评估和最佳回放。每个区间的新回放可用后，页面自动切换回放清单。

训练时传入 `--live` 可启用相机与进度写入，每新增 65,536 步滚动保存一次 `latest.zip`。每组正常结束时仍保存 `policy.zip` 和留出评估。

## 冻结 DINOv3 的 B 对照

在容器内运行下面的命令可复现 DINOv3 配置。去掉 `--dino-weights` 及其路径即为对照组。两组均从 `home` 开始，用相同的 B 奖励训练。正式训练保留每段排名前四的回放。

```bash
/opt/piper-plug-retry/bin/python -m sim.piper_fast_grasp.train --steps 87040 --seed 39 --envs 8 --eval-episodes 12 --dino-weights outputs/dinov3_hf_cache/dinov3-vitb16-pretrain-lvd1689m
```

此版本使用本机的预训练 ViT-B/16，将 120 × 160 顶视图上下补边后提取 8 × 10 个空间特征。视觉骨干在采样时冻结，PPO 各轮更新复用特征。策略用可学习的注意力汇聚图像特征，并结合本体状态输出动作。训练用的价值网络读取本体状态和盒子的世界坐标 XYZ、四元数 WXYZ。在 `demo --policy` 回放和留出评估中，策略只需要 RGB 和本体状态。续训与策略回放需要同目录的 `config.json` 以及其中指向的预训练权重。[DRIFT 论文](https://arxiv.org/html/2611.31588v1#S4)

## Gymnasium 接口

从项目根目录运行，容器解释器为 `/opt/piper-plug-retry/bin/python`，无窗口运行时先设置 `MUJOCO_GL=egl`。下面的 64 步用于验证 PPO 采样和更新。

```python
from stable_baselines3 import PPO
from sim.piper_fast_grasp.env import FastGraspEnv

env = FastGraspEnv(start="home")
try:
    PPO("MultiInputPolicy", env, n_steps=64, batch_size=32, n_epochs=1,
        device="cpu", seed=3).learn(64)
finally:
    env.close()
```

- B 方案的训练和评估全程从固定的 `home` 姿态起步。盒子中心在原位置的 X ±25 mm、Y ±45 mm 内采样，偏航 ±45°；整个训练使用同一分布。`reset(seed=...)` 可复现布局。
- B 的靠近奖励用双指内侧各一个标记点。在盒子长边或短边的一对相对面上，各取面中心向外 3 mm 的预抓点，计算左右指到两个点的平均距离。两组面及左右指的两种对应关系均参与取最小值。误差相对本回合最近纪录的改善量除以初始误差，即当步靠近得分，总计最多 +1。
- PPO 使用 RGB 和本体观测。默认从头训练，传入 `--resume <上一轮的policy.zip>` 可以恢复网络、优化器和累计步数，`--steps` 表示本轮新增的总环境步数。输出目录保存策略、参数、训练回合 CSV 及训练前后的逐回合评估。确定性动作和采样动作使用同一组留出布局，输出双指接触、有效抬升高度、保持成功、越界和载荷等诊断。
- `--envs` 可选 1、4 或 8。每次 PPO 更新始终使用 512 个样本，每个环境分别贡献 512、128 或 64 步。加上 `--benchmark` 会先预热 512 步，再计时执行指定步数的采样和参数更新，吞吐写入 `timing.json`。正式续训直接从原检查点加载。
- 正式训练每新增 **1,024,000 个环境步**，从这个区间内结束的训练回合中保存排名前 4 的完整回合。按 8 环境实测的 572 步/秒约为 30 分钟。用 `--rollout-save-steps N` 可调间隔（须为并行环境数的倍数），设为 0 可关闭。测速时自动关闭。正常结束时也保存最后一个不足整段的区间，候选少于 4 条时全部保留。跨区间的回合按结束步数归属，输出目录名使用模型的累计步数。
- 在 `best_rollouts/steps_起步_结束步/` 查看 `rank_01.mp4` 至 `rank_04.mp4`。抓稳成功优先，成功回合优先选用时短的。其余依次比较有效抬升、双指同时接触、更小的双指对准误差、累计奖励。每条视频配有记录初始摆位和实际动作的同名 NPZ；`index.json` 记录指标和本区间的完整回合数。在同版本仿真中可用 `python -m sim.piper_fast_grasp.demo --recorded <rank_01.npz> --video <replay.mp4>` 重放。
- 回看学到的动作时，将该次运行的 `policy.zip` 路径传给演示命令的 `--policy`，用 `--seed 10000` 可重现第一个留出摆位。视频角标区分 `PPO` 和几何脚本 `Script`。
- 每 20 ms 输入五维动作，范围均为 [−1, 1]。前三维为世界坐标 XYZ 位移增量，第四维为俯抓偏航增量，第五维为夹爪目标总开度，映射到 0–80 mm。MuJoCo 以 1 ms 步长积分。
- 策略观测含 `rgb`（120 × 160 顶视图）和 `proprio`（六关节位置与速度、两指位置和两个仿真执行器的力）。顶视图使用重建的相机外参及简化的针孔投影。物体真值、接触对与保持计时供仿真计分和诊断使用。
- 双指实际接触、盒子脱离其他支撑，并超过起始高度 5 cm，连续保持 0.25 s、相对夹爪位移不超过 3 mm 时，成功奖励为 +10。靠近和夹持抬升只对超过历史最好记录的进度付分，整轮上限分别为 +1、+2。耗时每秒 −0.3，超过 8 N 的接触载荷按超出量的时间积分扣分，系数为 0.12。8 N 是仿真正则项的起点。物体离开抓取区域扣 3 分并终止，4 s 超时截断。

当前任务覆盖单盒俯抓至稳定抬起。接触碰撞覆盖右臂与盒子、桌面，房间背景及另一侧机械臂作视觉参照。
