# r10 随机补料实验

仅在 5090 本地的 MuJoCo 仿真使用。需要已有 r10 权重、TopCam 标定、FoundationPose 环境和模型。没有真机入口。结果保存到 `outputs/produce_refill`。同名运行会更新该组本地数据。

```bash
.foundationpose/run python -m scripts.produce_probe.refill --tag feed --count 30 --seed 217830 --modes soft free center aligned --record
.foundationpose/run python -m scripts.produce_probe.refill --tag feed --count 30 --seed 217830 --modes loose --record
.foundationpose/run python -m scripts.produce_probe.refill --tag vision --count 30 --seed 217830 --modes soft --profiles clean stress --record
.foundationpose/run python -m scripts.produce_probe.refill --tag repeat --count 90 --seed 217860 --modes free --record
.foundationpose/run python -m scripts.produce_probe.refill --tag repeat --count 90 --seed 217860 --modes loose aligned center
.foundationpose/run python -m scripts.produce_probe.refill --tag verify --count 90 --seed 217860 --modes center --record
.foundationpose/run python -m scripts.produce_probe.refill_report
.foundationpose/run python -m scripts.produce_probe.refill_movie refill
.foundationpose/run python -m scripts.produce_probe.refill_movie streak
.foundationpose/run python -m scripts.produce_probe.refill_movie repeat
```

复测单独统计。相同投放参数下，视觉估计和实际轨迹会有差异。回放脚本按本次保存的区间导出，重跑后先核对场景编号和连续成功区间。

## 投放

每次只放一件。连续三次投放打乱香蕉、胡萝卜、柠檬的顺序。抛完随挥后保持 0.45 秒，空桌再等 0.42 至 0.93 秒。施加初始位姿、线速度和角速度，此后由接触动力学决定落点。新目标通过三帧稳定观测后，离线脚本给出启动信号，复用 r10 的实测回路和 100 Hz 仿真反馈。机械臂在保持姿态可直接转向下一件。保留原有角度、边缘和时效限制。

| 模式 | 预估触桌点范围 | 初始偏航，按 180° 对称 | 初始水平速度 |
| --- | --- | --- | --- |
| free | 30 × 30 cm | ±90° | 0.25–0.64 m/s |
| loose | 中间 11.2 × 19 cm | ±90° | 同上 |
| aligned | 30 × 30 cm | ±8.6° | 同上 |
| center | 中间 11.2 × 19 cm | ±8.6° | 同上 |
| soft | 中间 11.2 × 19 cm | ±8.6° | 0.075–0.192 m/s |

同一种子使用相同果种、方向和归一化投放参数，实际落点和上次抛出后的姿态可能不同。投放后 2 秒内未锁定则记为超时，仿真移走该件。动作中断会在下一件开启新场景，记录中的 scene 和视频分段可区分各次运行。

## 视觉与评分

使用标定相机渲染的 640 × 480 RGB-D，接入 CameraView、GPU FoundationPose 和桌面拟合。15 Hz 在仿真时钟下取样，等待目标和复查时处理图像。视频右侧是重新渲染的同步视角，底栏是记录的延迟结果。点线轨迹供回放查看。仿真坐标用于投放、物理监测和评分。

| 视觉配置 | 设定时延 | 随机跳帧 | 合成扰动 |
| --- | --- | --- | --- |
| clean | 50 ms | 0% | 无 |
| noisy | 80–130 ms | 8% | 图像偏移 ±1 px 和标准差 0.25 px 的抖动，深度偏差 ±1 mm 和标准差 1.2 mm 的噪声，3.5% 深度空洞 |
| stress | 120–220 ms | 22% | 上述偏差、抖动、噪声和空洞比例乘 2.5 |

扰动是敏感度试验参数。夹爪负载来自仿真执行器反馈的缩放与截断。两者均未完成真机校准。日志中的 seen 只表示至少一帧对正确类别给出 FP 3D。所报失败原因按最后十次观测中最常见的界面提示归类，多个条件可能同时不满足。启动延迟只统计已启动样本，从首次检测到接触桌面到允许动作。成功要求双指夹持时抬高至少 7 cm、完成挥动并沿 −Y 飞行超过 20 cm，另计 55–75 cm 的次数。采用扩展平桌测离手到首次接触的距离，接料盘无碰撞，不能据此推断入盘率。
