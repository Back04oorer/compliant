# Legion 反馈下的腕部 XYZ 估力 · 2026-12-15

5090 离线实验。**新估力器减少了提前让位，仍有轻推漏检和回位点滞后。** 固定时机下抓稳 69/72，随机时机和时长下抓稳 113/144。把“受推后主动让位、撤力后回起推点、再夹住并抓稳”都算进去，分别只有 14/72 和 14/144。现有证据不支持将它直接用于真机。

原 [V7](NERO_DURATION_PPO.md) 的居中版 Student、PPO、导纳、夹爪、MIT 增益和关节限制均保持不变。原 V7 文件 SHA-256 为 `dbc7c9fb1dad92b4659cd9286c6a4f248d7a080c45e0afd339516e32270ad29c`。MIT 拟合文件前缀为 `2efb0df2d593`。新模型是独立估力器，只有离线适配代码。没有改 Legion 菜单、启停驱动、采集新数据或下发电机指令。

- [5090 实验目录](../outputs/pose_student/legion_observer_08/) 中的 [候选权重](../outputs/pose_student/legion_observer_08/aug05c3/observer.pt) 使用第 33 轮，SHA-256 前缀为 `72dfde533da9`。其文件结构与 V7 策略不同，通过离线适配器加载。
- [汇总](../outputs/pose_student/legion_observer_08/results.json)、[采样诊断](../outputs/pose_student/legion_observer_08/records.json)、[无推回放拟合](../outputs/pose_student/legion_observer_08/alignment.json)、[逐轮训练结果](../outputs/pose_student/legion_observer_08/aug05/learning.json)、[固定时机回合](../outputs/pose_student/legion_observer_08/anchor.jsonl) 和 [随机时机回合](../outputs/pose_student/legion_observer_08/variable.jsonl) 都保存在本机。

## 一、真机历史数据和无推校准

用 Legion 上居中版和早期版 TopCam 抓取的已完成 MCAP，提取 20 回合、2,804 条已接收目标。关节位置、速度、关节时标来自桥接端同一次采样，保留原策略输入和整包时标供对照。只取从起步到首次张口小于 47 mm 或指尖中心离桌低于 45 mm 之前的片段，排除少于 20 帧的短分步。没有人工推力标签，把这段自由运动近似看作无主动外推，仍可能有接触或扰动。按录制文件划分，同一录制文件里的回合不跨组。

| 分组 | 抓取片段 | 帧数 | 关节间隔 P5 / 中位 / P95（ms） | 符合 10 ± 1 ms |
| --- | ---: | ---: | --- | ---: |
| 训练，12 月 14 日至 23:53 开始的录制 | 8 | 465 | 5.02 / 10.57 / 16.54 | 136/457 |
| 验证，23:59 开始的录制 | 1 | 98 | 4.86 / 10.87 / 18.79 | 16/97 |
| 测试，12 月 15 日三份录制 | 3 | 162 | 4.98 / 10.62 / 16.55 | 48/159 |

另核对 Legion 与 5090 的四份相同 MIT NEXT 示范。66 段、62,570 帧，按各自边界重算约 25 ms 的后向速度，得到 62,372 帧。NEXT 原生速度是 20 ms 差分。12:00:56 的 20 段整份留出，另 46 段用于训练。12:14:43 那份也用于原始动力学辨识，未列为独立测试。示范仅作自由运动压力测试，不能用作已知外力标签。

- [驱动](../dual_arm_teleop/scripts/student_feedback.py) 对各组关节在约 25 ms 前寻找实际位置帧。以训练记录的相邻位置插值重建速度，15–40 ms 网格里 28 ms 误差最低。25 ms 和 28 ms 的训练速度 RMSE 分别为 0.0788 和 0.0716 rad/s。
- [无推预测](../sim/piper_fast_grasp/legion_fit.py) 从同一起始状态出发，以已接收目标驱动独立 1 kHz MuJoCo。仅在训练组扫描相对回执的有效时间偏移，−10 到 +10 ms，步长 2 ms。选中 +2 ms。测试组位置 RMSE 从 0.00357 降到 0.00331 rad，速度 RMSE 从 0.09873 降到 0.09824 rad/s。这个偏移包含系统建模误差，不等同于实测硬件延迟。
- 之前的 0/541 和 158/541 取每个居中版回合前 95 条目标。这里另外剔除了可能接触的片段，只在留出文件上报告最终结果，分母不同。

### 真机日志回放

| 估力输入 | 可产生估力的帧 / 全部帧 | 触发过让位的抓取片段 | 触发过让位的留出 NEXT 片段 |
| --- | ---: | ---: | ---: |
| V7 整包时标 | 0/162 | 0/3 | 未测 |
| V7 改用桥接端关节快照 | 48/162 | 3/3 | 未测 |
| 新网络，不加入实测残差样本 | 150/162 | 3/3 | 20/20 |
| 新网络，加入实测残差样本 | 150/162 | **0/3** | **1/20** |

新网络需要前 4 帧积累历史。三段留出抓取共一帧通过置信检查且合力超过 0.5 N，峰值 1.73 N，未形成持续让位。留出 NEXT 有 4/17,860 个有效帧超过 0.5 N。NEXT 张口和高度按自由运动条件固定，回放只查触发。各组都使用历史指令，不把估计结果写回历史轨迹。**不能把 0/3 解释成真机零误报，也不能从这些数据估算真机对 2 N 的灵敏度。**

## 二、5090 训练和盲测

[MuJoCo Warp 采样](../sim/piper_fast_grasp/legion_sim.py) 每批 4,096 对轨迹、12 批，共 3,078,689 个通过筛选的训练帧。力施加在手腕 `gripper_base` 质心，世界 XYZ 合力 0–20 N，无额外力矩。每对共用相同的目标和动力学，分别有推及无推。三类输入包括实测位置和速度加配对仿真差值、按历史指令直接仿真、从独立状态库生成新动作。合成样本采用实测时标序列、各关节组异步采样、约 25–31 ms 速度窗口、角度量化、速度噪声、回执偏移和惯量及摩擦扰动。实测片段短时，目标保持末值，实测叠加组只在真实记录长度内计分。训练、验证、测试分别使用不同录制文件和状态库切片。

[估力网络](../sim/piper_fast_grasp/legion_observer.py) 用前一指令、当前关节观测、时标及相对独立无推预测的偏差。无推预测只从可用初始条件和过去的指令积分，不读取同对仿真的无推真值、当前推力、未来目标或接触标记。重复或大于 25 ms 的间隔不产生有效历史窗。训练加入自由运动弱负样本，并随机叠加其他真实片段的相关偏差，降低记住特定轨迹的风险。两组均以 5 帧为输入，最近 3 次估计的方向一致性和置信度一起筛选，阈值 0.65。先用验证集选定，未按测试结果调整。模型输出送入原 V7 柔顺逻辑。

[测试明细](../outputs/pose_student/legion_observer_08/confirmed.json) 包含 4,096 条合成序列。无推统计至少 200 ms 的连续轨迹。受推统计可观察到至少 150 ms 且施力至少 150 ms 的片段。命中要求起推前未介入，起推后 150 ms 内触发，某一有效估计至少 0.5 N 且与受力方向夹角不超过 60°。方向判断只用于打分。RMSE 按每帧 XYZ 误差向量的模长计算，包含开始、撤力和历史不足输出零的帧。

| 同一组合成测试 | 无推触发 | 起推前已经让位 | 150 ms 内命中 | 全帧 RMSE |
| --- | ---: | ---: | ---: | ---: |
| V7 关节时标对照 | 871/871 | 1,931/2,361 | 358/2,361 | 14.90 N |
| 同结构，不加入实测残差样本 | 328/871 | 292/2,361 | 1,940/2,361 | 4.03 N |
| 加入实测残差样本 | **3/871** | **0/2,361** | **2,184/2,361** | **3.10 N** |

不加入实测残差的对照也复用了采样时序和指令，移除的是实测与仿真叠加样本、额外实测弱负样本和相关残差扰动。V7 对照使用原 10 ms 判定和固定 76 mm 张口作自由运动预测。新模型持续受力满 100 ms 后的 RMSE 为 2.63 N，撤力满 100 ms 后仍有 270/25,007 帧估计超过 0.5 N。合成序列反复使用少量实测动作，不能按数千次独立真机实验理解。

| XYZ 合力 | 150 ms 内命中 | 命中率 | 命中时间中位数 |
| --- | ---: | ---: | ---: |
| 2 N | 227/388 | 58.5% | 87 ms |
| 5 N | 392/408 | 96.1% | 63 ms |
| 10 N | 376/376 | 100% | 53 ms |
| 14 N | 394/394 | 100% | 49 ms |
| 18 N | 420/420 | 100% | 45 ms |
| 20 N | 375/375 | 100% | 44 ms |

## 三、固定 PPO 的抓取闭环

[CPU MuJoCo 对照](../sim/piper_fast_grasp/legion_closed.py) 使用仿真方块位姿，100 Hz 控制、1 kHz 物理。仅估力输入模拟关节延迟、编码量化和差分窗口，其余控制环使用原仿真状态。采样延迟来自留出抓取的关节快照至回执时间再加拟合偏移。旧估力器用相同延迟输入按整毫秒判断 10 ms 间隔。理想对照用 V7 原始瞬时速度。没有运行实时相机、FoundationPose 或真机。

| 条件 | 无推抓稳 | 无推触发 | 受推抓稳 | 推前触发 | 完整让位、回位、再抓稳 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定时机，原 V7 理想反馈 | 12/12 | 0/12 | 72/72 | 0/72 | 70/72 |
| 固定时机，估力恒零 | 12/12 | 0/12 | 34/72 | 0/72 | 0/72 |
| 固定时机，旧估力器加延迟反馈 | 12/12 | 12/12 | 62/72 | 42/72 | 0/72 |
| 固定时机，新估力器加延迟反馈 | 12/12 | 0/12 | **69/72** | **0/72** | **14/72** |
| 随机时机，原 V7 理想反馈 | 23/24 | 0/24 | 123/144 | 0/144 | 114/144 |
| 随机时机，旧估力器加延迟反馈 | 22/24 | 22/24 | 120/144 | 84/144 | 1/144 |
| 随机时机，新估力器加延迟反馈 | 23/24 | 0/24 | **113/144** | **0/144** | **14/144** |

固定组为 356000–356011，每个摆位按六档力在 0.20 秒起推，摆位之间交替持续 0.5 或 2 秒。随机组为 357000–357023，各摆位的方向、时机和时长固定，六档力配对。抽样范围为接近阶段 0–0.65 秒起推、持续 0.01–2 秒，实际覆盖 0.02–0.64 秒和 0.08–1.99 秒。另两组曾参与调参的演示摆位不计入上述结果。统计保留未施满和未触发的回合。随机组 113 次最终抓稳中有 106 次在撤力后才首次夹住，99 次同时触发过让位。旧估力器多次提前干预，已改变真正受推时的姿态，不能凭最终抓稳数字判断推力识别是否正确。

**回位标准**沿用 V7。撤力后 450 ms 内连续 3 个 100 Hz 样本距起推位置不超过 12 mm。完整过程还需推前未介入、推中触发、撤力时沿力位移超过 12 mm、撤力后才首次夹住并通过原抓稳判据。固定组新估力器触发延迟中位数 60 ms，此时末端移动中位数 23.9 mm，控制器记录的回位点距真实起推点中位数 12.7 mm。64/72 回到了控制器的回位点，14/72 回到了真实起推点。随机组对应 111/144 和 25/144。两组都暴露出触发滞后，回到控制器记录的位置不能替代原标准。固定组有两次 2 N 超时和一次 20 N 模型关节超限。

下一步应独立检验更早识别弱推和利用事前轨迹估计起推位置，继续保留原起推点作为评测基准。实物估力的方向和幅值还需要同步的已知推力数据，当前候选仅作离线研究。

## 复现本轮候选和匹配对照

在 5090 的 `~/Brian/compliant` 运行。使用这次由 [MCAP 提取脚本](../scripts/topcam_v7/export_observer.py) 生成的日志和 5090 上校验一致的四份 H5。重新采样训练可能有 GPU 数值差异。选择空目录保存新结果，保留原实验。

```bash
set -e
export PYTHONPATH=.:.foundationpose/tools
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
X=$(mktemp -d outputs/pose_student/legion_observer_repeat.XXXXXXXX)
cp outputs/pose_student/legion_observer_08/trials.jsonl.gz "$X/"
M=sim.piper_fast_grasp
PY=.venv-lift/bin/python
.foundationpose/env/bin/python -m "$M.legion_data" "$X" --next
"$PY" -m "$M.legion_data" "$X"
"$PY" -m "$M.legion_fit" "$X"
"$PY" -m "$M.legion_fit" "$X" --reference
(
  export PYTHONPATH=.venv-lift-gpu/lib/python3.14/site-packages:.venv-lift/sim-packages:.:.foundationpose/tools
  "$PY" -m "$M.legion_sim" "$X" "$X/pairs02" --pairs 4096 --batches 12
  "$PY" -m "$M.legion_observer" "$X" "$X/pairs02" "$X/aug05" --history 5 --epochs 44 --augment .85
  "$PY" -m "$M.legion_observer" "$X" "$X/pairs02" "$X/sim05" --history 5 --epochs 44 --augment .85 --sim-only
  "$PY" -m "$M.legion_baseline" "$X/pairs02"
)
"$PY" - "$X" <<'PY'
from pathlib import Path
import sys
from sim.piper_fast_grasp.legion_audit import configure
root = Path(sys.argv[1])
for name in ['aug05', 'sim05']:
    configure(root/name/'observer.pt', root/(name+'c3')/'observer.pt')
PY
"$PY" -m "$M.legion_audit" "$X" test "$X/confirmed.json" packet legacy sim05c3 aug05c3
"$PY" -m "$M.legion_closed" "$X" "$X/anchor.jsonl" --workers 14
"$PY" -m "$M.legion_closed" "$X" "$X/variable.jsonl" --workers 14 --variable --count 24 --kinds candidate legacy ideal
"$PY" -m "$M.legion_report" "$X"
"$PY" -m pytest -q -p no:cacheprovider tests/test_legion_observer.py tests/test_residual_ppo.py
```
