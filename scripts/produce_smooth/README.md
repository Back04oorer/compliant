# r12 离线抓抛实验 · 2026-12-16

本目录只在 5090 训练和验证。Legion 9 → 4 保持 r11b。模型沿用 r11b 的腕姿、七轴和夹爪、试提、重抓和低弧线抛出网络，未加入轨迹规划。r12.npz 包含腕姿网络与此次的反馈系数，仍依赖本机 r10、低弧线等既有权重和标定，不能单文件替换真机策略。

## 训练方法

每次锁定水果时，PPO 根据目标中心、朝向、种类和转场标志输出一组参数，在 100 Hz 的七轴控制里持续生效。速度外推增益同时取决于相邻速度增量的变化。接近、下探和下探首步分别学习如何利用前一拍已约束的指令。原始速度与旧版速度外推独立保留。仿真批评测为取全程峰值会继续计算，达到阈值的一律判失败。连续仿真中达到阈值会立即中止本轮。

五轮分别更新 80、64、48、48、32 次，每次对 48 个共同场景做成对采样，每个场景两次闭环，共 26,112 次训练回合，不含验证与重跑。每个分支按开发集选取权重，均保留负面结果。初轮沿用旧版重抓范围，后续训练和全部对照按 r11b 执行。训练期间使用过两段 r11a 日志中的起姿和时钟，固定输入回放与 13 组起姿属于诊断。随机测试和网格也用于筛选候选。holdout 的 900 例另用新种子，未参与训练或调参。

最终采用第一轮第 64 次更新的反馈参数，加上 reserve 第 32 次更新的前三轴接近余量。reach 分支固定这些权重后继续 PPO，验证集上初始化的接近增益优于后续更新，故保留第 0 次的接近增益 0.31、0.27（经 tanh 后进入反馈）。这两项是初始化值。更快的 tempo 和按高度调整发力的候选在部分近端香蕉上碰桌，未采用。单用 combined 也在 39000294 的第 3 次重新定位后发生夹指碰桌。不能从已通过的有限测试推断真机无风险。

## 对照与口径

| 指标 | r11b | r12 |
| --- | ---: | ---: |
| 正常来料成功 | 4,018 / 4,663 | 3,978 / 4,663 |
| 独立留出集成功 | 788 / 900 | 788 / 900 |
| 共同成功的 3,778 例平均用时 | 2.188 s | 2.214 s |
| 共同成功例离手速度 | 2.011 m/s | 2.016 m/s |
| 共同成功例七轴角加加速度 RMS | 367.7 rad/s³ | 314.6 rad/s³ |
| 高噪声速度估计 RMSE | 0.153 rad/s | 0.114 rad/s |
| 无额外噪声的 13 组起姿速度估计 RMSE | 0.043 rad/s | 0.057 rad/s |
| 4,903 例中碰撞 / 速度预警 / 力矩触顶 / 接近超时 | 3 / 12 / 6 / 6 | 0 / 0 / 0 / 6 |

仿真关节速度最高为对应阈值的 72.43%，独立速度预警通道最高 98.99%，执行器力矩最高到仿真预算的 91.74%。连续视觉测试单独记录，峰值速度为对应阈值的 74.89%。配对用时差中位数加 10 ms，均值加 25.94 ms。主要缺口是抓取用时、边界网格的成功率与低噪声速度误差。

[原始结果与配对统计](../../outputs/produce_smooth/report.json)中，r11b 和 r12 是全部样本，old 和 new 只统计同一种子两版都成功的样本。single 汇总 4,663 个正常来料，all 另含 180 个错位或二次错位和 60 个目标消失的场景。消失场景的预期结果为 no_target。单件成功要求无异常、完成随挥、抬起至少 7 cm、往 −Y 抛出超过 20 cm 并落下、无二次接触。耗时截至随挥结束，含重试，不含来料等待。launch 为水果离手的三维速度模长。速度估计误差是接近至闭合阶段每回合对 MuJoCo 瞬时七轴速度的 RMSE 取均值，单位 rad/s。jerk 是按实际控制间隔计算的七轴角加加速度 RMS。rough 是目标角二阶差分 RMS，单位度。

- [固定反馈回放](../../outputs/produce_smooth/shadow.json)将同一段编码器反馈与同一切换时刻传给两个控制器。仅统计首次合爪前的部分。13 次中有 12 次进入下探。J7 指令平均跳变从 8.29° 降至 2.18°。这不能测出真机的实际振动。
- [连续投料](../../outputs/produce_smooth/r12_free_noisy.json)用合成 RGB-D、真实 FoundationPose 推理与随机投料。沿用连续测试的成功口径，需随挥、抬起至少 7 cm、落点沿 −Y 超过 20 cm。r12 成功 23/30，r11b 21/30。5 次未等到稳定 3D、1 次释放未完成、1 次只有 12.2 cm。异常后仿真可重建场景。视频取同一场景第 23 至 29 件，每 4 个 100 Hz 原始状态取 1 帧，25 fps，无插帧或变速。
- 工作范围保持 30×30 cm 与半径 55 cm 的交集。覆盖 5×5 个位置、24 个朝向、三种水果，以及物性、速度噪声、视觉偏差、时钟抖动和延迟随机化条件。每 1 ms 检查仿真位置、速度和执行器力矩。前三轴速度阈值为 π rad/s，后四轴为 1.25π rad/s，力矩预算为项目原有的 [40,35,25,16,4,5,3] N·m，仅供仿真。未验证驱动器电流、温升、实际扭矩、刹车或真实碰撞余量。

## 本机复现

从仓库根目录执行。需要本机既有仿真数据、权重和两份按 SHA-256 固定的日志。为降低内存占用，各阶段顺序运行。重跑会覆盖同名实验输出。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
out=outputs/produce_smooth
"$py" -m scripts.produce_smooth.train --steps 80 --workers 12
"$py" -m scripts.produce_smooth.train --tempo --steps 64 --workers 12
"$py" -m scripts.produce_smooth.train --reserve --steps 48 --workers 12
"$py" -m scripts.produce_smooth.combine
"$py" -m scripts.produce_smooth.train --reach --steps 48 --workers 12
"$py" -m scripts.produce_smooth.train --height --steps 32 --workers 12
cp "$out/reach_selected.npz" "$out/r12.npz"
"$py" -m scripts.produce_smooth.shadow r12
"$py" -m scripts.produce_smooth.evaluate recorded random shake grid retry fresh holdout --workers 12 --recompute
env -u PYTHONPATH .foundationpose/run python -m scripts.produce_smooth.series r11b
env -u PYTHONPATH .foundationpose/run python -m scripts.produce_smooth.series r12
env -u PYTHONPATH .foundationpose/run python -m scripts.produce_smooth.movie r12 23 29
"$py" -m scripts.produce_smooth.report
"$py" -m pytest -q tests/test_produce*.py
```

离线重验已保存的候选可直接执行 `sha256sum --quiet -c config/candidates/5090-produce-smooth-r12-20261216.sha256`。
