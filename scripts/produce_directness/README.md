# r19 接近、复查和回执

## 胡萝卜这次为什么结束

Legion r18 的 `20261217_102158_9ecefe50` 实机记录中，三次试提后 PPO 都选择 OPEN。前两次重新定位成功，第三次复查时第 473 至 490 步使用同一采集时间。第 490 步被接受时帧龄 195.22 ms。第 491 步帧龄 200.349 ms 超过 200 ms，桥接记录 `target_skipped` 并返回 `wait_for_pose`。随后确认 MIT 保持。全程没有进入起抛，日志里没有电机故障。没有同期 RGB-D，无法确认卡帧发生在采集、推理还是显示，也不能由 OPEN 断言实物一定没夹到。

在 5090 上用原始 r18 包、关节与视觉记录逐步复查，490 个已接受的阶段和决策一致。起始状态使用第一帧反馈近似，最大关节指令差 0.000015 rad，夹爪差 0.026 mm。按实机反馈做正向运动学，头一次接近走了 24.79 cm，首尾直线 12.21 cm。仿真使用同一起姿、目标估计与反馈间隔，未复现连续失手。两版仿真都夹起了胡萝卜。[对照视频](../../outputs/produce_directness/compare.mp4)前段四分之一速，后段原速。

## 采集与回执

[视觉处理](vision.py)让主线程继续收帧，单个工作线程执行 FoundationPose，每次至多一个未消费任务。控制端检查真实采集时间。锁定仍检查原始观测时刻和当前任务、复查请求，过期结果丢弃。实际断流或真正回执不一致仍结束并走保持流程，不重发。Legion 在新包中用静止香蕉实拍缓存与 FP 实际推理，首帧额外注入 240 ms 延迟，丢弃一帧 333.4 ms 的结果，第 14 帧收到三次新观测确认。模拟 30 Hz 输入最大间隔 33.4 ms。未测试实际设备断流。

## 训练与取舍

冻结 r18，在每次接近开始时用实测高度、目标平面偏差、朝向和类别产生 16 个 PPO 残差系数。原七轴和夹爪控制仍以 100 Hz 计算。残差影响接近输入、关节速度反馈、下探过渡、开口与已有重抓动作。沿用原试提、重抓判断和抛后回收，不加路径规划。首轮候选在仿真发生一次碰撞，未部署。第二轮调整初始化和奖励，使用开发集选中的第 48 轮 `r19b.npz`，部署名 `selected.npz`，与首轮 `r19.npz` 不同。

[汇总](../../outputs/produce_directness/results.json)含 1,800 和 900 组独立随机样本及 600 组偏低起姿样本。脚本中 `edge` 只是第二批随机样本的文件前缀。完成率计算所有样本，路径等均值只用双方都成功的 2,819 对。多走距离为首次试提前的末端行程减首尾直线，七轴折返为各轴绝对总行程减净变化绝对值再求和。直线仅用于比较。

| 指标 | r18 | r19 |
|---|---:|---:|
| 整轮完成 | 2976/3300 | 2951/3300 |
| 触发重抓后完成 | 84/155 | 91/185 |
| 离手后再次碰爪 | 190/3205 | 193/3186 |
| 接近路径 | 43.99 cm | 40.74 cm |
| 接近多走 | 8.10 cm | 4.86 cm |
| 七轴折返 | 1.53 rad | 1.11 rad |
| 首次试提前向上累计 | 9.15 mm | 0.92 mm |
| 首次试提前用时 | 1.186 s | 1.182 s |
| 整轮用时 | 2.376 s | 2.380 s |
| 平均抛距 | 64.01 cm | 63.63 cm |

新版速度、速度检查值和力矩峰值分别占对应限值 69.0%、98.6% 和 79.1%。3,300 组中两版各有 20 例未停稳，碰撞 2 → 0。重抓分母由各版策略决定。独立干扰组（移动、遮挡、多次偏移和 24 次空区）共 336 组，完成 292 → 293，触发重抓后完成 272/284 → 268/279。两版空区均未挥臂。

23 组实机起姿重建完成 23 → 22，r19 有一次离手再碰。连续带噪合成 RGB-D 30 件完成 23 → 22。r19 其中四件等定位超时，发生重抓的四件全部完成。另测首次定位尝试偏移 92 mm，30 件完成 21 件，触发重抓的 24 件完成 20 件。合成视觉不验证真机采集时序。

## 离线复核

5090 需要原 r18 目录镜像和 r18、r17d 训练产物。训练会覆盖同名候选和日志。独立部署包只取[指定输入](../../config/candidates/legion-directness-r19-inputs-20261217.sha256)，在空目录从已校验的 r18 包构建。实际路径和离线入口见[交接](../../docs/CONTEXT.md)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_directness.train
$py -m scripts.produce_directness.train --refine
$py -m scripts.produce_directness.audit r19b known edge shift low random
$py -m pytest -q tests/test_produce*.py
unset PYTHONPATH
.foundationpose/run python -m scripts.produce_directness.series r19b
.foundationpose/run python -m scripts.produce_directness.series r19b --bias
.foundationpose/run python -m scripts.produce_directness.movie r19b
$py -m scripts.produce_directness.report
```
