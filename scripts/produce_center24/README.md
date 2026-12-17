# r24 抛后高位回收

2026-12-17，5090 本地实验，基线 b99fb2fc70b2。同步暂停，未部署或启动真机。离线权重 [r24.npz](../../outputs/produce_center24/r24.npz)，配合原 r23 下探模型使用。视频为 [两件接续原速回放](../../outputs/produce_center24/r24.mp4)。入口与设备配置保持原样。

## 训练范围

只更新 r22 现有随挥 PPO 的 8 × 42 权重。r23 首次下探、接近、夹爪、试提和重试、抛出、滤波、保护限制与 200 Hz 控制沿用原版。七轴修正仍由原策略根据当前件的类别、位置和朝向确定。张爪请求开始的前 25 拍保留原指令。没有新增回位阶段、固定关节姿态、笛卡尔路点或动作规划。下一件的信息只出现在仿真回报里。

以当前抓取区的 1 cm 网格做面积加权，910 个点的水平中心约为 (−40.3, −0.3) cm。训练中同时计入停点偏距、停点到区域各点的平均直线距离、实际回收路程、制动、低速时间、加加速度及任务结果。用 33–43 cm 的软奖励区间表达高位待机，实际高度由策略决定。相机遮挡按标定光心到网格上方 3 cm 的射线估算。另测停下时两指与夹爪外壳到桌面、基座和模型内固定件的最小距离。没有纳入现场未建模设备，也未运行 FoundationPose。

第一阶段 84 轮。其后分别比较两件接续训练 48 轮和强调转向平滑的训练 64 轮。后者在 150 组开发集上制动较轻，进入最后 36 轮两件联合微调。两个样本共享相同的初始条件和扰动，动作加相反噪声，按配对回报计算优势，PPO 的概率比裁剪范围为 0.8–1.2。训练期间一次进程退出，首次重跑又遇到环境重启。随后提高了第二件未到达试提时的损失，重新从完整的 64 轮检查点训练。最终使用完整重跑的 joint36，早期中断的权重未用于导出。

## 评估口径

- repeat 复跑 r23 的 360 组。new 为额外 600 组筛选场景。arc64 在其中两次合爪时指尖碰桌，r23 有一次同类故障。三组场景已用于选版。blind 另取 600 组新种子，独立报告。三组都采用留出时钟库，单件回归另取 600 个种子。
- 第二件继承上一件结束时的实际关节角和夹爪开度。重建仿真时重置速度与物体并提供下一件的视觉锁定。这里测的是停稳后再抓，未模拟实际等待识别所需时间、在线打断随挥或人体进入。
- 两件成功以全部启动的组数为分母。停点与转向比较取两版首件都成功的组。路程和下一抓时间取两版均完成两件且第二件无需重试的配对。回收路程从第一件全张爪请求算至停稳，下一抓路程从第二件动作开始算至第一次试提。二者相加，包含抛出后为居中多走的一段。位置以夹爪中心实际轨迹为准。两件总耗时在两版均完成的组上统计，含重试，不含识别等待。
- 制动沿用 r22 在张爪后 90–450 ms 的切向减速度峰值。转向低速时间为 160–450 ms 内末端速度低于 0.13 m/s 的时长。整轮加加速度沿用 r23 的 30 ms 采样三阶差分。视频按第一件张爪请求对齐，选用两版均成功且运动指标接近各自中位数的样本。视频下方数字为该段整次统计。

## 选版记录

在 150 组开发对照中，r23、pair48、arc64、joint36 两件均完成的组数依次为 105、113、112、110。new 里的 247、521、575 三个索引分别暴露了两版策略的指尖碰桌问题。pair48 在 247 上触发位置限制，joint36 在三组中全部完成，见 [碰撞复跑记录](../../outputs/produce_center24/collision_review.log)。新的 600 组筛选样本完成 353 → 435，旧 360 组复跑完成 209 → 256。另测单件两版都完成 500/600。筛选和独立复测分开统计。

## 新种子复测

以下为 blind 的 600 组配对实验。两版首件都完成 526 组，抛距均值 62.7 cm，整轮均为 2.640 s。下一抓运动对比有 332 对。回收多走 10.7 cm，下一抓少走 21.1 cm，合计减少 10.5 cm。对配对差值重采样 3,000 次，均值减少量的 95% 区间为 9.8–11.1 cm。

| 指标 | r23 | r24 |
| --- | ---: | ---: |
| 两件均完成 | 376/600 | 451/600 |
| 接近第二件未及时稳定 | 106/526 | 19/526 |
| 首件停点到作业区中心的水平距离均值 | 25.9 cm | 12.9 cm |
| 水平偏距不超过 15 cm | 52/526 | 344/526 |
| 夹爪中心高度均值 | 52.6 cm | 40.8 cm |
| 夹爪中心高度第 5–95 百分位 | 36.3–68.1 cm | 27.1–55.5 cm |
| 回收 / 下一抓路程均值 | 54.2 / 70.4 cm | 64.9 / 49.3 cm |
| 合计路程 | 124.6 cm | 114.2 cm |
| 第二件启动到首次试提 | 1.476 s | 1.297 s |
| 首件转向低速时间均值 | 3.68 ms | 0 ms |
| 首件转向峰值减速度均值 | 14.16 m/s² | 16.15 m/s² |
| 首件整轮末端加加速度均方根均值 | 60.70 m/s³ | 64.91 m/s³ |
| 两版均进入第二件抛出阶段，离手后再碰爪 | 27/415 | 34/415 |
| 第二件重试后成功 / 有重试 | 13/19 | 26/34 |
| 第二件开度超差 | 3 | 2 |

332 对里下一抓路程全部缩短，合计路程有 316 对缩短。共同完成的 349 对两件总耗时 5.398 → 5.234 s。首件停稳后夹爪外壳与两指到桌面的最小间隙 24.9 → 17.3 cm，到模型底座及固定件的最小间隙 30.8 → 19.9 cm。两版的 526 个停点均未遮挡采样网格射线。新策略更靠近中心，也更靠近桌面和固定件。它没有消除等料停顿，转向制动和第二件再碰爪也需改进。该批未出现关节限值、速度、力矩、制动约束越限或与桌面碰撞。这些结论限于本批仿真数据。

## 离线复核

以下命令从 compliant 根目录运行，依赖已有历史模型和实测时序库。重跑会在本机写入结果。只校验当前候选可以使用 `sha256sum -c config/candidates/5090-produce-center-r24-20261217.sha256`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
py=.venv-lift/bin/python
$py -m scripts.produce_center24.train --workers 9
$py -m scripts.produce_center24.train --refine --workers 9
$py -m scripts.produce_center24.train --arc --workers 9
$py -m scripts.produce_center24.train --arc --refine --workers 9
for model in r23 pair arc joint
do
  $py -m scripts.produce_center24.evaluate "$model" dev --workers 9
done
$py -m scripts.produce_center24.evaluate arc new repeat single --workers 9
$py -m scripts.produce_center24.evaluate joint --export
for model in r23 r24
do
  $py -m scripts.produce_center24.evaluate "$model" new repeat single blind --workers 9
done
$py -m scripts.produce_center24.contacts
$py -m scripts.produce_center24.report
MUJOCO_GL=egl MESA_SHADER_CACHE_DISABLE=true $py -m scripts.produce_center24.movie
$py -m pytest -q tests/test_produce_reach21.py tests/test_produce_hz200.py tests/test_produce_rate.py tests/test_produce_directness.py tests/test_produce_reach21_deploy.py tests/test_produce_coast22.py tests/test_produce_dive23.py tests/test_produce_center24.py
```
