# 200 Hz 离线对照 · 2026-12-17

只用于 MuJoCo。Legion 9 → 4 仍为 r19，抓抛指令 100 Hz，右从臂启动参数中的控制和发布均为 200 Hz。未改动真机入口、启动参数或模型。未做 400 Hz 实验。

## 时钟

[双频控制](control.py)复用已部署的 r19 权重。抓取、试提、重试、出手时机及其记忆维持 10 ms 一次。测试版用当前目标和上一实际输出的中点做本周期第一条七轴请求，再过一次原有位置、速度和力矩约束。5 ms 后用新关节位置、速度及开口重算学习到的反馈项和限幅，独立运动学缓存避免计数器前进两次。夹爪在两个更新周期内分两步达到本次请求，每步最多 0.8 mm。动作时长保持不变，没有重新训练 200 Hz 的上层 PPO。

[仿真](bench.py)两组均按 1 ms 积分，5 ms 一次更新。100 Hz 参考组把同一目标保持两次。两组夹爪总延迟均为 10 ms，速度窗口不变。同种子下用同一模型、位置扰动、延迟和接触检查。原 r19 的额外速度噪声只施加在两组共有的 10 ms 主采样。中间采样使用仿真关节速度的窗口均值。开发集 120 组中选择 split，七轴指令二阶差分最小。[原速视频](../../outputs/produce_rate/hz.mp4)使用常规组和干扰组各第一例。下方为同一关节最近 120 ms 的目标角度，纵向每格 5°，各自居中显示。两段独立起姿。

## 实验结果

[统计](../../outputs/produce_rate/results.json)中完成率使用所有有料场景，运动量使用常规组两版都成功的 526 对。关节加加速度按 5 ms 同一时间网格上的仿真关节位置三阶差分计算，末端沿用 30 ms 采样口径。各项先对单条轨迹计算，再取样本均值。

| 指标 | 100 Hz | 200 Hz |
|---|---:|---:|
| 常规完成 | 541/600 | 543/600 |
| 常规触发重抓后完成 | 16/30 | 13/28 |
| 离手后再次碰爪 | 34 | 28 |
| 关节加加速度均方根 | 246.70 rad/s³ | 207.19 rad/s³ |
| 末端加加速度均方根 | 71.89 m/s³ | 71.37 m/s³ |
| 整轮用时 | 2.360 s | 2.369 s |
| 抛距 | 63.21 cm | 63.39 cm |
| 干扰组有料完成 | 150/156 | 152/156 |
| 干扰组触发重抓后完成 | 135/139 | 138/139 |
| 4～6 ms 波动完成 | 541/600 | 537/600 |

重抓分母由各自策略触发。干扰组另有 12 个无目标样本，均无挥臂。波动组复用常规组种子，每 10 ms 中间更新随机提前或推后 1 ms，主时钟仍固定，未模拟丢包和更长的调度阻塞。正常、干扰、波动组均无速度、位置或仿真力矩预算越限。200 Hz 常规组速度、估速检查、力矩峰值分别占 68.9%、97.2%、71.3%，两版常规组各有 5 次未停稳。仿真预算无法证明实机余量。

[Legion 内存仿真](../../outputs/produce_rate/legion.log)使用现有 r19 包的 MeasuredProbe、模拟反馈、JSON 编解码与三件连续投料。1,238 次输出，剔除件间等待，平均 200.03 Hz。间隔 P95 5.81 ms，最大 6.69 ms，单步计算含编解码最大 2.52 ms。没有使用 ROS、真实 MIT 回执、CAN 或相机。原部署桥仍只接受 100 Hz。

## 离线复核

在 5090 主检出执行。计时脚本需要从已校验的 r19 模拟包目录导入该包的 sim 和 scripts，追加本目录所在仓库根目录到 Python 搜索路径，再执行 `python -B -m scripts.produce_rate.paced --pace`。它只使用内存中的场景和模拟反馈。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_rate.bench dev base fresh split lead partial
$py -m scripts.produce_rate.bench test base split
$py -m scripts.produce_rate.bench shift base split
$py -m scripts.produce_rate.bench jitter base split
$py -m scripts.produce_rate.report
$py -m pytest -q tests/test_produce_rate.py tests/test_produce_directness.py
unset PYTHONPATH
.foundationpose/run python -m scripts.produce_rate.movie
```
