# r17 离手后再次触指实验

父策略为 [r16d](../produce_retry/README.md)。训练与测评在 5090 离线完成。模型、逐件记录和视频存放在本机 `outputs/produce_separation/`。运行前需要原有的仿真包、形状库、相机环境和 r16d 系列权重。2026-12-17 将 r17d 接入 Legion 的 9 → 4。已验证离线指令链路，未操作真机。

## 复现和评分

先复跑 r16d 随机 3,000 件中 18 件重抓后再次触指的案例。沿用原程序在每个 1 ms 物理步的受力接触判定。挥臂时要求双指持有期间最高抬升超过 35 mm，随后无接触。若分开不足 5 ms 又接触，重置离手时刻，计入 `bounces`。间隔达到 5 ms 且落地前再次接触手指，计为再碰。每件最多计一次再碰，另累积触指毫秒数和各接触点法向力对时间的积分。这个积分是法向冲量标量之和。对每件逐一核对原有的再碰标记，评估期间也核对试提、重抓和锁定历史。

原 18 件中有 17 件在首次全开请求后 52 至 99 ms 才真正分离，另有 1 件香蕉在全开请求前约 100 ms 已滑脱。再次触指相对离手的中位时间为 11 ms。10 件胡萝卜中有 9 件在 12 ms 内再碰。仅观察 100 Hz 的夹爪命令会漏掉一些短暂接触。录像以双方各自实际离手为零时刻，原始间隔 1 ms，50 帧每秒播放，约为原速的 1/20。零点前的蓝色条也包含短暂脱离后接触。

完整成功沿用 r16d 定义，包含抬升至少 7 cm、落地、沿负 Y 方向飞行超过 20 cm、无再碰和检查故障。实际离手件数用于再碰率的分母。重抓成功率以触发重抓的物品数为分母，含未能重新锁定的情况，专门的空区测试另计。平均抛距和弧高按各自成功件统计，报告的 `paired` 按共同成功件统计。所有成功指标都是仿真值，未验证真机落点、速度或夹爪的实际响应。

## 策略和训练

- 固定 r16d 的感知、试提、是否重抓、关节与夹爪限制。策略仍在 100 Hz 生成动作。新增的时序基函数和可学习的系数范围为人工设计。没有引入轨迹规划，也没有用接触真值来选择动作。
- r17 在首次全开请求时从水果类别、抓取位置、腕角、重新锁定历史、夹爪开度和滞后、七轴速度预测 13 个系数。用关节编码器对应的运动学雅可比计算沿夹指开合方向的速度分量，按两个时间窗调整前 21 个控制周期的七轴随挥。奖励同时考虑完整抛出、再碰、法向冲量、接触时间、弧线、抛距、平顺性和原有限值。配对 PPO 训练 50 轮选第 20 轮。
- r17b 冻结 r17，训练试提后挥臂的关节和开爪输出，40 轮选第 40 轮。胡萝卜从 r16d 单独训练全开后的动作，40 轮选第 30 轮。r17c 按类别打包开发集选出的权重，香蕉用 r17b，胡萝卜用单独训练的版本，柠檬用 r17。前三次训练每轮 28 对正负采样，共 7,280 次探索。开发集 480 件，胡萝卜专用开发集 420 件。训练池 1,813 件，含上一轮训练用的 133 件自然重抓。
- r17d 固定 r17c 权重，再采集独立的 9,000 件随机摆放，其中 432 件自然触发重抓。前 6,000 件中有挥臂观测的重抓用于补充训练，后 3,000 件中的用于补充开发集。只用重新锁定这一历史观测调制新增的五个随挥系数。额外奖励按实际离手后第 6、10、15、22、32、45、60 ms 的两指至水果最小有符号几何距离计算。该距离仅供训练评分。PPO 再训 48 轮，共 2,688 次探索。
- 原 18 件仅用于复测。随机物理测试三组分别为 3,000 件、2,400 件和 1,800 件。独立扰动组 570 件包括移动 210、二次错位 90、偏移 120、遮挡 90 和空区 60。合成 RGB-D 连续实验沿用 r16d 的视觉判据，投放顺序相同，先前的运动会改变下一件的起始姿态。第一次锁定额外偏移 9.2 cm 的组单列。

## 结果及边界

选择 r17d 第 16 轮，另存的第 48 轮检查点为空文件，未用于部署或清单。训练和开发集使用的自然重抓与下表分离。完整记录见[配对报告](../../outputs/produce_separation/report_r17d.json)、[新增自然重抓](../../outputs/produce_separation/unseen_report.json)和[视觉报告](../../outputs/produce_separation/report_fp.json)。

| r16d → r17d | 件数 | 实际离手 | 再碰 | 完整成功 |
|---|---:|---:|---:|---:|
| 随机三组总计 | 7,200 | 7,003 | 606 → 425 | 6,309 → 6,491 |
| 其中自然重抓 | 333 | 208 | 27 → 25 | 173 → 175 |
| 新增 6,000 件中的自然重抓 | 333 | 205 | 28 → 19 | 167 → 177 |
| 扰动组的重抓 | 446 | 442 | 21 → 8 | 421 → 434 |

随机三组离手后再碰累计法向冲量从 1.369 降至 0.442 N·s，平均成功抛距从 63.67 变为 63.76 cm。原 18 件消除 4 件，同组重抓新增 3 件。三组中不足 5 ms 的短间隔总数从 14,192 降至 13,756，至少出现一次短间隔或再碰的件数从 6,456 增至 6,493。再碰尚未消除。新增 6,000 件先运行 r16d，再对所有自然重抓配对复测。另对两件触发速度估计检查的胡萝卜 118201570、118205185 单独复测，两版都触发，峰值分别占阈值的 100.49%、100.33%，没有提高限值。合成 RGB-D 常规组完成 20/30，偏移组完成 23/30，其中触发重抓后完成 22/24。

## Legion 接入

按[部署输入清单](../../config/candidates/legion-separation-r17d-inputs-20261217.sha256)构建独立包，保留 r12。清单在新目录命名为 `separation.sha256`，先校验 r12 的 `speed.sha256` 及其内容，在新目录用 `PYTHONPATH="$HOME/Brian/produce-speed-real-20261216-r12" python3 -B -m scripts.produce_separation.package_r17` 复用打包工具。仅适用于尚未构建的目录。正式目录和自检命令见[项目交接](../../docs/CONTEXT.md)。

开爪和移开可能在同一控制周期触发。保留旧日志的最后决策，增加完整的 `r17_decisions` 和随挥字段。每次试提检查 18 mm 夹爪命令、抬升超过 10 mm 及相应决策。保留原独立速度检查。正式目录自检通过 8 组 1,810 条模拟 MIT 指令，覆盖原位连续、两次错位后重抓、空区、边缘和转腕样本。

## 离线命令

在仓库根目录用模块入口运行。复跑会写入同名实验文件。

```bash
export PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv-lift/bin/python
$py -m scripts.produce_separation.trace
$py -m scripts.produce_separation.bench
$py -m scripts.produce_separation.train
$py -m scripts.produce_separation.replay
$py -m scripts.produce_separation.audit test shifted holdout
$py -m scripts.produce_separation.train --early --name r17b --workers 15 --steps 40 --seed 17265
$py -m scripts.produce_separation.train --carrot --name carrot --workers 15 --steps 40 --seed 17351
$py -m scripts.produce_separation.select
$py -m scripts.produce_separation.replay r17c
$py -m scripts.produce_separation.audit test shifted holdout blind --model r17c
$py -m scripts.produce_separation.record r17c test 98121168 98122360 98121869 98122572
$py -m scripts.produce_separation.mine
$py -m scripts.produce_separation.clearance
$py -m scripts.produce_separation.replay r17d
$py -m scripts.produce_separation.audit test shifted holdout blind --model r17d
$py -m scripts.produce_separation.generalize
$py -m scripts.produce_separation.record r17d test 98121168 98122360 98121869 98122572
$py -m pytest -q tests/test_produce*.py
unset PYTHONPATH
.foundationpose/run python -m scripts.produce_separation.movie r17c 98121168 98122360 98121869 98122572
.foundationpose/run python -m scripts.produce_separation.series r17c --bias
.foundationpose/run python -m scripts.produce_separation.series r17c
.foundationpose/run python -m scripts.produce_separation.movie r17d 98121168 98122360 98121869 98122572
.foundationpose/run python -m scripts.produce_separation.series r17d --bias
.foundationpose/run python -m scripts.produce_separation.series r17d
python3 -m scripts.produce_retry.metrics outputs/produce_retry/{r16d_offset,r16d_natural}_free_noisy.json outputs/produce_separation/{r17_offset,r17c_offset,r17c_natural,r17d_offset,r17d_natural}_free_noisy.json --out outputs/produce_separation/report_fp.json
```
