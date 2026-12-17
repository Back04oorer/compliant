# NERO 共用桌垫连续抓扔 PPO · 2026-12-15

5090 参加训练的是 CPU 版 MuJoCo 4.1.0 和 PyTorch 2.15.0。复用[共享区场景及入盘验收](NERO_PRODUCE_TOSS.md)，香蕉、胡萝卜、柠檬各一件。只使用仿真真值。没有接入相机、FoundationPose、J 版受推让位、人员检测或真机。

## 决策与控制

[分阶段 PPO](../sim/piper_fast_grasp/produce_ppo.py) 每件最多产生三个决策。三个策略网络和对应的价值网络从随机权重开始训练。动作以原有 [CEM 参数](../sim/piper_fast_grasp/produce_toss.json)为中心。底层保留手写阶段、逆运动学、平滑插值和夹爪响应，未训练从相机图像直接输出七轴指令的网络。

| 时机 | 网络输出 |
| --- | --- |
| 首次或上一件挥动结束后 120 ms | 三个类别的概率，选择下一件 |
| 到达目标上方 | 局部抓点 XYZ 修正，夹持开度，下探、闭爪、抬升时长，提前闭爪时间 |
| 抬升完成 | 对准时长、摆角、摆动时长、松爪时机、抛出准备高度修正 |

39 维观测含三件道具的 XY、偏航正余弦及与夹爪的平面距离，可选类别、当前类别、七轴位置相对起点的差值、速度、开度和指尖中心位置。每三件必须抓完三类，刚扔完的一类下一件不可选，避免反复选择最近的物体。选定后锁定到本次结束。物体不重叠，补料时只重新放置已收走的一件。

每次挥动结束后共保留 1.23 秒观察窗口。先跟随 120 ms，再花 860 ms 直接移动到下一件上方，末尾 250 ms 继续验收。首件另用 580 ms 接近。仍要求双指承力抬升至少 100 mm，离爪后自由飞行至少 90 ms、向盘移动至少 65 mm，首次接触盘体、最终留在盘中且由盘底支撑。碰撞、重新碰指、越界、未抓稳等均结束会话。原版检查回到起始位，新版检查下一抓上方目标，最大关节偏差 0.03 rad、指尖误差 15 mm、开度误差 3 mm。控制和验收 100 Hz，物理 1 kHz。

## 两轮训练

每个策略和价值网络各含两层 64 单元 Tanh。选物使用带掩码的分类分布，连续动作用固定标准差 0.4 的高斯分布，采样后经 tanh 映射到执行范围。每批 16 个会话，每个最多 6 件，使用当批固定权重采样。按会话计算 GAE，折扣 0.94、λ 为 0.87，PPO 概率比裁剪 0.2，最多 5 轮更新。奖励计入耗时、到下一件的距离、验收成功与中断。训练步数统计仿真控制周期，策略决策数另列。

| 版本 | 种子起点 | 更新次数 | 控制步数 | PPO 决策数 | 探索时成功 / 尝试 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 70000 | 48 | 1,378,453 | 12,803 | 4,117 / 4,269 |
| 02 | 74000 | 56 | 1,653,560 | 15,456 | 5,059 / 5,152 |

01 的第 48 次更新在 91000–91011 的长测中完成 7/12 组，908/913 件通过。五次中断均为胡萝卜，其中 2 次碰撞，3 次未通过盘内验收。02 重新初始化网络，缩小抓点与抛出动作的调整范围，选物奖励改为相对当前可选目标平均距离的缩短量。第 39 次更新后一个仿真进程退出，从第 32 次检查点恢复策略、价值网络和 Adam 状态，并行数从 16 改为 8。第 33–39 次更新的记录与中断前逐条一致，重复计算未重复计入步数。

每 8 次更新后用 82000–82015 各连续 6 件验证，优先完整会话数、成功件数、连续段耗时中位数。02 首个达到 2.99 秒且 96/96 的候选为第 40 次更新，保存在 `best.pt`。在 96000–96007 各 100 件的测试中完成 6/8 组，692/694 件通过。两次都是香蕉离爪后又碰指。该批原版和零更新版本分别为 800/800、800/800，中位耗时为 4.49、3.53 秒。短验证无法排除长序列中断，因此另做长序列筛选。

## 长测与最终候选

用[长序列筛选](../sim/piper_fast_grasp/produce_ppo_select.py)比较 02 第 8 至 56 次更新间的 7 个检查点。种子 84000–84007，每组 60 件，优先通过完整组数、成功件数，再取总用时较短者。第 8、24、32、48 次均完成 480/480 件。其中第 48 次最快，共 1,446.59 秒。第 40 次只完成 2/8 组，有 6 次香蕉离爪后再次碰指。保留原始检查点和短测记录。

最终使用 5090 上的 [long.pt](../outputs/produce_ppo_02/long.pt)，与 `ppo_048.pt` 逐字节相同。SHA256 为 `36f40c85e6c27c79e789a47f83b302ef44b63d5819f04e526c80631c8e0ed624`。第 48 次更新时已训练 1,422,304 个控制步，累计 13,224 次策略决策。原版 `produce_toss` 和已打开的窗口保留。

三组最终测试都使用新种子 102000–102007，每个会话连续补料 100 件。起始摆位一致，选物和补料顺序可以不同，无法视为 800 对相同轨迹。中位用时排除每组首件，总时间包括首件，换算为仿真时间。

| 版本 | 完整会话 | 验收件数 | 连续段单件中位数 | 总时间 |
| --- | ---: | ---: | ---: | ---: |
| 原版 CEM，每件回起点 | 8/8 | 800/800 | 4.49 s | 3,591.99 s |
| 直接衔接，PPO 零更新 | 8/8 | 800/800 | 3.53 s | 2,828.70 s |
| 直接衔接，PPO 第 48 次更新 | 8/8 | 800/800 | 2.98 s | 2,398.42 s |

最终候选香蕉 267/267、胡萝卜 268/268、柠檬 265/265，通过 5 种三件排列。首件中位用时 3.56 秒，全部 800 件中位飞行时间 160 ms，沿盘方向移动中位数 151 mm。相比零更新，连续段缩短 0.55 秒，约 15.6%。原版与零更新间还改变了路径、预设时长、关节插值与选择逻辑。各版使用同一套物理和入盘检查，末端到位判据按各自目的地计算。这批结果不能推断长时间无故障、相机定位误差或真实人机混合补料表现。

## 快速版连续抓扔

[快速版](../sim/piper_fast_grasp/produce_fast.py) 沿用第 48 次更新的三个策略网络，无新增训练。执行时在 PPO 动作基础上缩短下探、闭爪、抬升和对齐时间。闭爪提前量再增加 100 ms。挥动结束 10 ms 后选下一件。转场根据最大关节行程定时，使用平滑加减速和速度、动力学前馈。每 1 ms 记录七轴实际关节速度，超过 5 rad/s 结束会话。沿用原有 100 Hz 控制、碰撞检查和入盘标准。

机械臂到达下一件上方且上一件接触盘底后，就可以下探。上一件仍持续观察至挥动结束后 1.23 秒，最后 25 个控制周期检查完整外形，末次要求盘底支撑。验收通过才补料。末件原地等到验收结束。计时从初始场景稳定后开始，包含首次接近和末件等待。记录中 `elapsed` 截止到达下一件上方，`verified_s` 是从开始到该件验收通过的累计时间，`drain` 是末尾补足的观察时间。

调参中，过快转场出现关节超速，过短抓扔出现漏抓和松爪后碰指。首次 123000–123007 对照中，快速版在种子 123006 的第 35 件胡萝卜滚至盘边时中断，共通过 734/735 次尝试。调整反向胡萝卜的起抛位置，Y 增加 20 mm、Z 降低 10 mm。该批种子转作开发使用。

最后两版各用 154000–154007 全新种子，8 组各 100 件。共用初始摆位与物理模型，各自执行选物和补料。下表连续段使用每组相邻验收时刻之差，共 792 个间隔。吞吐量按整组计时。

| 版本 | 通过 | 连续段中位数 | 第 95 百分位 | 总时间 | 每仿真分钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [上一版](../outputs/produce_fast_01/long_154000.json) | 800/800 | 2.99 s | 3.09 s | 2,400.47 s | 20.0 件 |
| [快速版](../outputs/produce_fast_01/fast_154000.json) | 800/800 | 1.73 s | 1.81 s | 1,399.90 s | 34.3 件 |

快速版首件验收中位数 3.16 秒，关节峰值 4.573 rad/s。以上结果限于使用真值和自动补料的仿真。未测试相机、人员补料或真机。种子 102000 的[原速对照](../outputs/produce_fast_01/compare.mp4)左侧为上一版四件，右侧为[快速版六件](../outputs/produce_fast_01/fast.mp4)。各自结束后定格，计数按验收时刻增加。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_fast --view
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_fast --evaluate --seed 154000 --count 100 --sessions 8
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --evaluate --checkpoint outputs/produce_ppo_02/long.pt --seed 154000 --count 100 --sessions 8 --out outputs/produce_fast_01
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_fast --seed 102000 --count 6 --video outputs/produce_fast_01/fast.mp4
```

## 查看与复现

在 5090 仓库根目录运行。默认读取 `outputs/produce_ppo_02/long.pt`，未做长序列选择时采用对应目录的 `best.pt`。可显式指定 `--checkpoint`。窗口按空格暂停或继续，关闭窗口退出。此入口为自动补料，原手动按键入口保持 CEM。当前版本核对了无窗口执行与[原速四件回放](../outputs/produce_ppo_02/long.mp4)。

```bash
XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 MUJOCO_GL=glfw .venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --view
```

复现第二轮时使用新输出目录。第一轮训练改用 `--version 1 --seed 70000 --updates 48`。续训需要带上原训练参数和同一目录的 `--resume` 检查点。续训会从该检查点重新生成后续记录和模型。选模与评估分别记录在 `selection.json`、`long_102000.json`、`ppo_000_102000.json` 和 `reference_102000.json`。

```bash
out=outputs/produce_ppo_repeat
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --train --seed 74000 --updates 56 --out "$out"
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo_select --out "$out"
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --out "$out" --evaluate --sessions 8 --count 100
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --out "$out" --evaluate --sessions 8 --count 100 --checkpoint "$out/ppo_000.pt"
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --out "$out" --reference --sessions 8 --count 100
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_ppo --out "$out" --video "$out/long.mp4" --count 4
.venv-lift/bin/python -m pytest -q tests/test_produce_ppo.py tests/test_produce_toss.py tests/test_plastic_produce.py tests/test_plastic_lemon.py tests/test_fast_grasp.py
```
