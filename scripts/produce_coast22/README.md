# r22 抛后惯性随挥

2026-12-17，5090 本地 MuJoCo 实验，基线 b99fb2fc70b2，双机同步暂停。Legion 9 → 4 仍为 r21。所有下述路径均从 compliant 根目录开始。结果在 `outputs/produce_coast22/`。对比视频 [r22.mp4](../../outputs/produce_coast22/r22.mp4) 包含三种水果原速及香蕉、胡萝卜四分之一速。

## 真机记录

本轮找到的最新记录为 Legion r20 的 `20261217_114409_23b6fcf3_0.mcap`，本地副本 `r20.mcap` 由 measure.py 校验。没有找到可供对照的 r21 动作记录。r20、r21 共用抛后控制。63 段中 11 段无目标，52 段记录为随挥完成。这个状态只证明指令段结束，不能确认水果落点。

取首次全张爪请求的发送时刻为零，基于反馈采样时间和七轴位置做正运动学。转向时刻取 160–450 ms 内 Y 最小的位置，低速时间为同一窗口内末端速度小于 0.13 m/s 的累计时间。统一按 5 ms 重采样，速度、加速度和加加速度用 11 点三阶 Savitzky–Golay 估计。张爪请求早于物体实际离手。52 段中转向时刻中位数为 290 ms，速度谷值中位数为 0.044 m/s，低速时间中位数为 65 ms。保持确认中位数为 730 ms，届时最快关节转速中位数为 0.006 rad/s。转向时的低速早于最终保持。顺抛驱动已经衰减，回收驱动还在建立。

## 策略与选择

冻结 r21 中段扩区、接近、重抓、夹爪和运动约束，沿用 200 Hz。用测得的关节速度初始化驱动滤波，结合果种、位姿与时间基函数，PPO 学习七轴修正量。保留原有 PD 约束，无新增笛卡尔路径规划。训练 64 轮后增加终点偏差和额外行程代价，再优化 56 轮。早期介入有 12 例原本成功的样本出现再碰爪。最终显式延迟接入，张爪请求起第 0–24 帧完全保留原指令，之后平滑加权，到第 109 帧退出。原来变化的 18 例均回到基线结果。

最终离线包为 `r22.npz`，含父权重摘要、滤波、延后生效系数与 PPO 权重。`selected.npz` 仅含第二阶段训练结果，单独使用会漏掉延后生效条件。`metrics.json` 和 `final_metrics.json` 是中间实验。最终统计使用 `late_metrics.json` 和 `extended_*.json`。训练时序取前 10 段足够长的记录，验证取之后 14 段。每 5 个种子中 3 个使用记录的间隔和反馈延迟，其余沿用原有时序。接触、物体与测量随机化沿用 r21。

## 配对结果

600 组相同果种、位姿、初始关节、随机化和时序，含 150 组新增中段。两版成功样本完全一致。除计数外，下表均为 542 组共同成功样本的平均值。

| 指标 | r21 | r22 |
| --- | ---: | ---: |
| 成功 | 542/600 | 542/600 |
| 重试成功 | 15/21 | 15/21 |
| 再碰爪 | 32 | 32 |
| 张爪后转向低速时间 | 74.9 ms | 4.2 ms |
| 转向窗口速度谷值 | 0.041 m/s | 0.190 m/s |
| 张爪后 90–450 ms 峰值减速度 | 18.02 m/s² | 14.48 m/s² |
| 随挥末端加加速度均方根 | 168.3 m/s³ | 150.8 m/s³ |
| 张爪后 80–595 ms 末端行程 | 33.28 cm | 38.62 cm |
| 整轮关节加加速度均方根 | 239.8 rad/s³ | 242.0 rad/s³ |
| 单轮耗时 | 2.661 s | 2.661 s |
| 抛距 | 63.0 cm | 63.0 cm |

停稳位置偏移中位数 1.85 cm，P95 为 3.77 cm。两版各有 5 次开度超差和 3 次接近未及时稳定，均未记录关节位置、转速、制动约束、力矩越限或碰桌。结果仅适用于本次仿真。

另测 360 组两件接续，首件成功后传递实际停稳关节角和夹爪开度，重建下一件场景，无回起点动作。未模拟真人补料、持续视觉或全部动力学状态。首件均成功 303 次，第二件成功 221 → 220 次，13 次由失败转成功，14 次由成功转失败。第二件再碰爪 19 → 12，接近未及时稳定 50 → 58，仍需改善从不同停稳姿态接近下一件的表现。

## 复核

依赖已有 r21 仿真环境、历史模型与本地记录。顺序执行会重新生成对应权重和结果。仅校验当前文件可用 `sha256sum -c config/candidates/5090-produce-coast-r22-20261217.sha256`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_coast22.measure
$py -m scripts.produce_coast22.train
$py -m scripts.produce_coast22.evaluate
$py -m scripts.produce_coast22.refine
$py -m scripts.produce_coast22.evaluate --final
$py -m scripts.produce_coast22.transfer
$py -m scripts.produce_coast22.separation
$py -m scripts.produce_coast22.transfer --extended
MUJOCO_GL=egl $py -m scripts.produce_coast22.movie
$py -m pytest -q tests/test_produce_reach21.py tests/test_produce_hz200.py tests/test_produce_rate.py tests/test_produce_directness.py tests/test_produce_reach21_deploy.py tests/test_produce_coast22.py
```
