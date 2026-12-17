# NERO 八维抓扔 PPO 域随机化 · 2026-12-15 至 16 日

在 5090 离线 MuJoCo 上，从[八维动作策略](NERO_PRODUCE_DIRECT.md)第 2 轮第 16 次更新继续训练。保留原始权重。没有连接真机或相机。场景使用香蕉、胡萝卜、柠檬，共用 30 × 40 cm 区域，连续自动补料。

## 训练与扰动

[随机化环境](../sim/piper_fast_grasp/produce_dr.py) 在每个会话开始前恢复标称模型，再采样一套物理参数。物体重新补料时重新抽取位姿偏差。策略看到的物体位姿有偏差，验收仍用真实物体位置、接触和几何边界。下表是常规档 1.0 的均匀分布范围，仅为本轮鲁棒性实验假设，未按这一套果蔬、相机和实际通信测量标定。

| 项目 | 常规档范围 |
| --- | --- |
| 道具质量及惯量 | 3 件各自取标称的 70%–130%，每件 14–26 g，惯量按相同比例缩放 |
| 接触 | 物体摩擦参数 ±25%，桌面和盘 ±20%，指垫 ±20%。实际接触由 MuJoCo 混合 |
| 七轴 | 各轴阻尼 ±25%，关节摩擦损耗 ±15%，电机折算惯量 ±8%，增益 ±6%，阻尼与增益之比 ±2.5% |
| 夹爪 | PD 增益 ±12%，时间常数 76 ms ±22%，目标开度变化速率 160 mm/s ±15% |
| 通信 | 会话基础延迟 0–5 ms，每个包叠加 ±1 ms 抖动，取整至 1 ms，延迟期间保持上个包 |
| 模拟定位误差 | X、Y 各 ±3 mm，Z ±1.5 mm，偏航 ±3°，同一件的观测偏差在补料前固定 |

强档 1.5 将偏差幅度乘以 1.5。没有模拟物体形变、视觉漏检、错认或真实 FoundationPose 推理。原有夹爪单周期延迟保留。控制仍为 100 Hz，实际收到动作的时间有抖动。策略转换力矩请求时只使用标称执行器增益。每步依然由 PPO 输出 7 轴和夹爪开度，无路径规划或旧反馈器代替动作。

[训练入口](../sim/piper_fast_grasp/produce_direct_train.py) 启用 `--dr --focus`。夹爪分支由 14 个输入增至 16 个，增加指令和反馈开度，初始新增连接权重置零。保留原负担均衡、轴速、加速度、力矩及验收奖励，另在出手早期按物体朝盘方向的进展加分。16 个会话一批，每组最多 3 件，前 24 次更新逐步增大扰动。此后每批 2 组无扰动、6 组常规、8 组强扰动。完成 96 次更新，875030 个控制步，带探索噪声时通过 4297/4461 件。未改变 5 rad/s 中断、飞行时间、位移、盘内外形及支撑等条件。

## 独立评估

两版使用相同初始布局种子和物理参数。每类物体每次补料的测量偏差、指令抖动也用配对随机流。选物顺序和完成时长可能不同。首个失败即停，以完整组数为主，件数分母是实际尝试次数，间隔为相邻验收通过时刻之差的中位数。

第 96 次更新在 372000 起的 48 组六件、1.25 倍扰动筛选中完成 45 组，保存为 [selected.npz](../outputs/produce_dr_01/selected.npz)。以下是该权重与微调前的对照。

| 条件及种子起点 | 原版完整组 | 新版完整组 | 原版通过件数 | 新版通过件数 | 原版 → 新版间隔 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不扰动，340000，每组 100 件 | 8/8 | 8/8 | 800/800 | 800/800 | 1.84 → 1.88 s |
| 常规，400000，每组 6 件 | 81/96 | 93/96 | 530/545 | 563/566 | 1.83 → 1.88 s |
| 强档，400000，每组 6 件 | 59/96 | 70/96 | 439/478 | 468/497 | 1.83 → 1.88 s |
| 常规，420000，每组 100 件 | 5/8 | 2/8 | 535/538 | 309/315 | 1.82 → 1.87 s |

[常规档](../outputs/produce_dr_01/dr_400000_1_all.json)有两次飞行未达要求、一次重新碰指。[强档](../outputs/produce_dr_01/dr_400000_1.5_all.json)还有两次碰撞。420000 这批长测的三次飞行不足均为柠檬，另外三次外形边界未通过。短测提升不能推断百件连续运行表现。

## 百件复测与默认权重

考虑连续补料的目标，用 430000–430019 的 20 组、每组 40 件筛选第 16、32、48、64、80、96 次更新。按完整组数、通过件数、相邻验收间隔中位数排序。第 80、96 次更新都完成 16/20 组，分别通过 691、687 件。[第 80 次更新](../outputs/produce_dr_01/long.npz)作为域随机化入口的默认权重，SHA256 为 `7b581a44e2ffd734b558de5e0593d4493251dedaa6307bce0fb83ccb8581852c`。原八维入口保留。

| 常规扰动，每组 100 件 | 原版完整组 | 第 96 次更新完整组 | 第 80 次更新完整组 |
| --- | ---: | ---: | ---: |
| 420000–420007 | 5/8 | 2/8 | [1/8](../outputs/produce_dr_01/long_420000_1_all.json) |
| 440000–440023 | 14/24 | 14/24 | [17/24](../outputs/produce_dr_01/long_440000_1_all.json) |
| 两批合计 | 19/32 | 16/32 | 18/32 |

默认权重在两批百件测试中分别通过 284/291、2009/2016 件，中断原因合计为 8 次边界未通过、4 次飞行未达要求、2 次松爪后又碰指。每组提前失败时后续道具不再尝试，因此通过件数高并不保证能连续完成 100 件。两批结论不同，尚不能认为百件连续成功率有改善。

第 80 次更新在 400000 起的独立六件测试里，[常规档](../outputs/produce_dr_01/long_400000_1_all.json)完整通过 91/96 组、558/563 件，[强档](../outputs/produce_dr_01/long_400000_1.5_all.json)完整通过 71/96 组、476/505 件。两档验收间隔中位数均为 1.88 秒，原版为 1.83 秒。强档出现 2 次碰撞，均按失败中止。关闭域随机化时，在 340000 起的历史摆位中通过 800/800 件，中位数 1.89 秒。评估同时变更了训练分布、夹爪网络输入及出手奖励，不能把收益单独归因于其中一项。

## 在 5090 仓库根目录运行

[带关节速度和开度的原速六件](../outputs/produce_dr_01/long_joints.mp4)使用第 80 次更新，种子 410000，常规扰动。物重按香蕉、胡萝卜、柠檬排列。重放参数见[场景记录](../outputs/produce_dr_01/long_video.domain.json)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_dr --view --seed 410000
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_dr --seed 440000 --sessions 24 --count 100
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_dr --seed 400000 --sessions 96 --count 6 --strength 1.5
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_dr --seed 410000 --count 6 --video outputs/produce_dr_01/long_video.mp4 > outputs/produce_dr_01/long_video.jsonl
.venv-lift/bin/python outputs/produce_dr_01/long_meter.py
```

原版对照加 `--checkpoint outputs/produce_direct_02/selected.npz`，第 96 次更新加 `--checkpoint outputs/produce_dr_01/selected.npz`。原始日志和筛选脚本在本机 `outputs/produce_dr_01/`。以下为新目录重训命令。

```bash
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.produce_direct_train --ppo --dr --focus --device cuda --start outputs/produce_direct_02/selected.npz --out outputs/produce_dr_repeat --seed 375000 --workers 8 --sessions 16 --count 3 --updates 96 --lr 0.000018
```
