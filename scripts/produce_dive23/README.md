# r23 下探提速实验

2026-12-17，5090 本地 MuJoCo。工作目录为 compliant，双机同步暂停，基线 b99fb2fc70b2。未部署，未启动真机。结果在 `outputs/produce_dive23/`。原速 [并排录像](../../outputs/produce_dive23/r23.mp4) 沿用 r22 视频中香蕉、胡萝卜、柠檬的三个种子和反馈时序，按动作开始对齐。视频里的“合爪”从达到该果种的合爪高度算起，夹爪在此前已开始消除空行程。

## 调整

r22 的随挥修正起于张爪请求之后，和 r21 首次下探相同。复跑上一段香蕉时，下探开始到试提耗时 797 ms，其中约 396 ms 到达合爪高度。额外的 401 ms 包括夹爪运动、抓稳确认等。

保留 r22 的随机化、接近、试提、重抓策略、惯性随挥、限值及 200 Hz 控制。PPO 根据果种、位置和朝向，学习七轴驱动增益、速度差反馈、手腕增益、夹爪空行程和下探策略的起始帧。沿用重试策略中已有的入口时序机制。只改变首次下探的参考起点，传感器和仿真时钟持续运行。额外驱动按反馈高度连续衰减，到夹爪中心高 75 mm 时为零。原夹爪全闭条件和试提确认不变。未引入路径规划。

最初简单加力的对照在 90 组中出现 4 次碰撞，已放弃。训练 48 轮后用 90 组开发集选出第 12 轮。进一步微调 36 轮和消融测试未取得更好的综合结果。仅增加关节驱动的消融在 600 组里有一次碰撞，未采用。最终采用 `selected.npz` 导出的 `r23.npz`，依赖 `outputs/produce_coast22/r22.npz`。权重带有离线标记与父模型摘要。评估文件名里的 probe 是这一版的实验名，tuned、calm、drive、mixed、entry 均为对照。

## 结果

1,200 组筛选样本来自 same 和 fresh，含旧录像场景。冻结候选后在 600 个新种子上复测，均沿用留出的时钟库。1,800 组汇总仅供描述。计时按仿真时钟进行。下探从第一条 descend 到夹爪中心首次低于香蕉 29 mm、胡萝卜 27 mm、柠檬 41 mm 的时刻，按相邻采样线性插值。计时和动作比较取两版均成功且无重试的 1,409 对，含重试时间另列。

| 指标 | r22 | r23 |
| --- | ---: | ---: |
| 下探均时 | 365.7 ms | 306.3 ms |
| 香蕉 / 胡萝卜 / 柠檬下探 | 355 / 403 / 338 ms | 304 / 341 / 274 ms |
| 接近开始到试提 | 1.345 s | 1.275 s |
| 末端下行峰速均值 | 0.464 m/s | 0.560 m/s |
| 转向低速时间 | 3.92 ms | 3.84 ms |
| 抛距 | 62.89 cm | 62.44 cm |
| 整轮末端加加速度均方根 | 59.55 m/s³ | 61.52 m/s³ |
| 整轮关节加加速度均方根 | 241.86 rad/s³ | 254.16 rad/s³ |
| 单轮均时，含重试且两版皆成功的 1,471 对 | 2.656 s | 2.608 s |
| 筛选组成功 | 1,070/1,200 | 1,054/1,200 |
| 独立复测成功 | 513/600 | 521/600 |
| 合计成功 | 1,583/1,800 | 1,575/1,800 |
| 有过重试且最终成功 / 有过重试 | 42/65 | 72/96 |
| 离手再碰爪 | 125 | 126 |
| 开度超差 | 17 | 15 |

两版在这 1,800 组中均未记录关节位置、速度、力矩、制动约束越限或碰撞。另测 360 组接续，沿用 r22 的关节位置和开度传递方式。首件成功 303 → 298，连续完成两件 220 → 209。在两版都能开始第二件的 278 组里，第二件成功 200 → 198。提速使重试增多，末端及关节加加速度上升。真机效果未知。

## 复核

从仓库根目录运行，需要已有的 r22 模型、时钟库和历史模型。重新执行会更新本地结果。只校验文件可运行 `sha256sum -c config/candidates/5090-produce-dive-r23-20261217.sha256`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_dive23.train
$py -m scripts.produce_dive23.train --refine
$py -m scripts.produce_dive23.ablate
$py -m scripts.produce_dive23.evaluate r22 base same fresh chain
$py -m scripts.produce_dive23.evaluate probe selected same fresh chain
$py -c "from scripts.produce_dive23.evaluate import export; export('selected')"
$py -m scripts.produce_dive23.evaluate --holdout
$py -m scripts.produce_dive23.report
MUJOCO_GL=egl $py -m scripts.produce_dive23.movie r23
$py -m pytest -q tests/test_produce_reach21.py tests/test_produce_hz200.py tests/test_produce_rate.py tests/test_produce_directness.py tests/test_produce_reach21_deploy.py tests/test_produce_coast22.py tests/test_produce_dive23.py
```
