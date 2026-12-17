# r18 抓抛与香蕉定位

2026-12-17。冻结 r17d 权重，成对采样 PPO 残差。输入来自当前锁定的目标、编码器和正向运动学。接近段对偏离抓点方向的速度和关节滞后作修正，原有下探、试提、携带判断和重抓网络保持不变。没有逆运动学路径规划。成功挥臂的全开请求经过 21 个周期后，按朝补料侧的速度灵敏度施加七轴残差，平滑起落，尾端保留减速时间。回收方向与时间窗由设计指定，PPO 学习各轴增益。额外 27 个 100 Hz 周期只出现在正常挥臂后，结束位置随腕姿而变。

## 实验

[汇总](../../outputs/produce_efficiency/results.json)使用 1,200 和 1,800 个随机场景。在两版均成功的 2,539 对中，路径从接近首帧统计到首次试提。多走距离为路径减起终点间直线距离，直线不代表可行路径。回收只统计张爪第 22 帧至动作结束的 +Y 位移。

| 指标 | r17d | r18 |
|---|---:|---:|
| 完整成功 | 2676/3000 | 2669/3000 |
| 触发重抓后完成 | 86/155 | 89/164 |
| 离手后再碰 | 194/2903 | 185/2887 |
| 配对路径 | 50.26 cm | 46.78 cm |
| 配对多走距离 | 11.22 cm | 7.73 cm |
| 到首次试提 | 1.200 s | 1.224 s |
| 整轮 | 2.123 s | 2.422 s |
| 回收 | −0.51 cm | 6.20 cm |
| 抛距 | 63.83 cm | 63.89 cm |

新版随机组最高速度、速度检查值和力矩占对应上限 70.4%、96.8%、79.3%。另外复测旧版两个触发估速检查的场景和训练中旧版一个碰撞场景，三件在 r18 均完成。未上调限值。重抓率分母为各自策略触发的场景，不能视作同一批重抓。偏移组含 30 个空区和 180 个有料场景，有料完成 174 → 170。第二轮更强调速度的 PPO 未超过原开发集综合评分，使用首轮第 60 轮权重。

实际日志 20261217_100230_4e8682cb 的 22 组关节位置还原平均行程 56.72 cm，起终点直线 41.38 cm。用这些起姿、指令间隔和相机锁定位姿重建仿真，两版各 22/22，平均行程 54.80 → 50.05 cm。该实验不复现真实漏抓或物体位置误差。合成 RGB-D 连续 30 件完成 23 件，其中 2 次重抓完成，5 次等待定位超时，一次未确认松爪，一次接近未收稳。该序列使用原有合成 FP 管线，未用真机香蕉降级分支。[前三件原速视频](../../outputs/produce_efficiency/r18.mp4)。

## Legion 视觉

9 → 4 优先 FP 3D。仅当香蕉有当前 FP 中心，因 HEIGHT、Z、ERROR、FIT 或 SHIFT 被拒时，尝试使用当前深度支持的 XY 轮廓，检查尺度、曲率、桌面、高度、画面截断、中心重投影和原有抓取区。抓点高度按桌面加香蕉支撑高度换算。界面标记 FP 2D TABLE，普通 FP 2D、缺失桌面或深度、空画面不能触发抓取。首次抓取和重抓共用三帧稳定与时效检查。9 → 2 保持原版。

同一静止姿态两段实拍的正常 FP 3D 结果为 198/198，192 帧满足稳定锁定。对同一帧强制模拟拟合失败，轮廓定位 198/198，稳定可用 56/61 和 123/137。相对同帧 FP 3D 的 XY 差异第 95 百分位为 4.18 和 3.50 mm，偏航差为 4.46° 和 4.64°。这些是算法间差异，不能代替真值或实物准确率。原始录制没有保留当时卡在 2D 的画面。

## 离线复核

使用与 r17d 相同的 Python 环境和基线。训练命令会写入同名文件，先另存选定权重。audit 需要相应实机日志位于 outputs/produce_efficiency/real.mcap，校验 SHA 后才会回放。新包的构建输入见[清单](../../config/candidates/legion-efficiency-r18-inputs-20261217.sha256)。只在新目录构建，使用原包的 package_r11 工具。实拍验证在 Legion 独立包内用视觉环境运行 scripts.produce_efficiency.replay，参数为两个 desk.npz 路径。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_efficiency.train
$py -m scripts.produce_efficiency.train --refine
$py -m scripts.produce_efficiency.audit
$py -m pytest -q tests/test_produce*.py
unset PYTHONPATH
.foundationpose/run python -m scripts.produce_efficiency.series
.foundationpose/run python -m scripts.produce_efficiency.movie
```
