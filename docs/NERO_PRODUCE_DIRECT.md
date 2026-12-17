# NERO 七轴与夹爪直接动作 PPO · 2026-12-15

[仿真与评估](../sim/piper_fast_grasp/produce_direct.py) · [训练](../sim/piper_fast_grasp/produce_direct_train.py) · [偏离状态的模仿数据](../sim/piper_fast_grasp/produce_direct_data.py)

## 动作和观测

在 5090 上用 CPU MuJoCo 采样、GPU PyTorch 更新。每 10 ms 由同一 PPO 策略分布采样 8 个动作。前 7 个是带符号的关节力矩请求，按各轴尺度换算，再转换为当前 PD 执行器等效位置指令。第 8 个是夹爪开度，裁剪至 18–84 mm，保留原夹爪的速率限制与延迟。动作受执行器接口和关节限位约束，实际力矩由 MuJoCo 记录。没有策略残差叠加、路径插值、位姿 IK、雅可比反馈或示范动作接管。七轴网络为三层 128 单元，夹爪分支两层 48 单元，激活函数为 SiLU。两个分支联合计算八维动作概率比并更新。

观测共 40 维，包含目标类别、阶段、阶段计时、方位、开始张爪后的计时、开度、七轴角度与速度、指尖到当前任务目标的位姿误差和高度。夹爪分支使用前 14 维。仍使用仿真真值、原版冻结的选物策略、按类别的抓点先验和任务阶段提示。下探、闭爪、抬升和对齐分别给 23、28、25、29 步。阶段名只用于观测和验收，夹爪开合也由网络输出。摆动时以策略第一次发出全开命令为事件，继续输出动作，之后切换至下一件。有限评估末件完成转场后保持当前位置，等到验收结束。未训练从相机图像自主选物及决定所有阶段切换的策略。

## 训练过程

1. 用[旧反馈版](NERO_PRODUCE_SERVO.md)离线生成示范，种子 250000 起，192 组各最多 8 件。加入不同强度的控制噪声。记录 264392 步，训练 200 轮行为克隆。首次独立运行的 36 组四件测试仅有 12 组完成，主要问题为转场到位误差。
2. 让初始网络自己操作，在 253000 起的 384 组中收集到 97492 个接近和转场状态，用旧反馈器标注该状态的恢复动作。与前一批数据合并训练 180 轮，得到 `da.npz`。同批四件测试通过 144/144，另测 271000 起 360/360。
3. 两轮 PPO 均只使用当前策略与物理仿真交互。每次更新 12 个会话，每组最多 3 件。固定标准差的对角高斯，使用裁剪前样本计算概率比。GAE 折扣 0.996、λ 为 0.95，概率比裁剪 0.2，最多 4 轮小批更新，按 KL 控制策略更新。每 8 次更新保存策略并验证。
4. 第一轮种子 270000 起，48 次更新，333167 个控制步。按完整组数、通过件数、耗时和关节代价选第 40 次更新。第二轮用该策略初始化，重建价值网络与优化器，种子 290000 起，强化峰值惩罚。采样进程退出后从第二轮第 40 次检查点恢复网络及两个 Adam 状态，并行数由 12 降至 8。原检查点未保存随机数状态，恢复时重新设种子，41–45 只计重跑结果。
5. 第二轮候选统一按 281000–281007 各 15 件复测，先比较完整组数和通过件数，再比较单件总耗时、七轴均方根代价与峰值。最终对照使用不同种子 340000–340007，每组最多 100 件。不同策略可能选择不同的先后顺序，首个失败结束该会话。

## 奖励和统计

每次验收通过奖励 6，中断扣 7，双指持续夹持并抬升有额外奖励。扣除控制步耗时与转场距离。每步按 10 个 1 ms 物理采样计算下列代价。

- 负担均衡取七轴负担的方差。每轴负担为归一化速度的均方加归一化力矩均方的一半。
- 速度用 3.6 rad/s 归一化，超过 3.5 rad/s 另加平方惩罚。第二轮额外惩罚 3.15 rad/s 以上的峰值。5 rad/s 中断规则保持不变。
- 加速度以 48 rad/s² 归一化，第二轮增加超过 44 rad/s² 的瞬时惩罚。
- 力矩参考尺度依次为 40、35、25、16、4、5、3 N·m。第二轮增加超过参考尺度 80% 的惩罚。参考尺度用于奖励归一化，未标定为真机极限。

上面前三种物理量都有绝对代价，防止只靠增加空闲关节的动作来降低方差。沿用双指抬升、飞行、重新碰指、碰撞、盘内外形和盘底支撑等验收。按相邻验收时间差衡量节拍。未连接相机或真机。

## 结果与限制

第一轮带探索噪声通过 1714/1719 次尝试，第二轮 128 次更新共 906191 个控制步，通过 4566/4599。两轮共计算 1239358 个 PPO 控制步。16 个第二轮候选按独立验证分组筛选，最终[八维动作权重](../outputs/produce_direct_02/selected.npz)为第二轮第 16 次更新，沿用第一轮第 40 次更新的策略，共继承 388883 个 PPO 控制步。SHA256 为 `098b025f73d51ebc5fcf62c12511251e66a897c6e94827e0d63a07383d3946cc`。第 128 次更新的候选在 120 件验证中峰值速度更低，但总耗时较长，综合评分较低。

以下为 340000–340007 的独立测试，每个版本各 8 组，每组 100 件。

| 控制方式 | 通过 | 验收间隔中位数 | 总时间 | 轴速峰值 rad/s | 加速度峰值 rad/s² | 力矩峰值 N·m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [原手写反馈](../outputs/produce_direct_01/servo_340000.json) | 800/800 | 1.80 s | 1476.22 s | 3.51 | 50.97 | 37.09 |
| [预训练后，PPO 更新前](../outputs/produce_direct_01/da_340000.json) | 800/800 | 1.84 s | 1501.43 s | 4.15 | 75.47 | 40.43 |
| [第一轮第 40 次更新](../outputs/produce_direct_01/best_340000.json) | 800/800 | 1.84 s | 1497.82 s | 4.10 | 59.68 | 37.37 |
| [第二轮第 16 次更新](../outputs/produce_direct_02/selected_340000.json) | 800/800 | 1.84 s | 1494.06 s | 4.10 | 60.71 | 37.43 |

第二轮入选策略通过香蕉 265 件、胡萝卜 268 件、柠檬 267 件。验收间隔第 95 百分位 2.12 秒。按 J1 至 J7 排列，速度峰值为 3.66、2.31、4.10、3.56、2.22、3.77、3.12 rad/s，均方根为 1.16、0.61、0.75、0.77、0.40、0.83、1.04 rad/s。1494060 个毫秒样本中仅 J3 有 45 个超过 4 rad/s，预训练后为 72 个。PPO 主要降低预训练策略的加速度和力矩峰值，与上一版反馈器相比仍有速度和冲击差距。第二轮对第一轮也只有小幅总时间收益。单批通过全部 800 件不能外推到长期无故障或真机。

## 复现与查看

在 5090 仓库根目录运行。[原速六件视频](../outputs/produce_direct_02/joints.mp4)显示 40 ms 窗口内的七轴峰值和夹爪实测开度。除八维策略外，选物还依赖 `outputs/produce_ppo_02/long.pt`。保留旧训练目录。以下查看命令无需启动训练。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_direct --view
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_direct --evaluate --seed 340000 --sessions 8 --count 100 --workers 8
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_direct --seed 102000 --count 6 --video outputs/produce_direct_02/direct.mp4 > outputs/produce_direct_02/direct.jsonl
.venv-lift/bin/python outputs/produce_direct_02/meter.py
```

本次使用以下训练参数。重训需独立输出目录，训练日志按新文件创建。第二轮中断后使用 `--resume outputs/produce_direct_02/last.pt` 代替 `--start`，并指定 `--workers 8 --out outputs/produce_direct_02/resumed`。筛选脚本及视频标注脚本随实验保存在本机输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_direct --collect --sessions 192 --count 8 --seed 250000
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.produce_direct_train --device cuda --epochs 200
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_direct_data
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.produce_direct_train --device cuda --extra --epochs 180
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.produce_direct_train --device cuda --ppo --seed 270000 --updates 48
.venv-lift-gpu/bin/python -m sim.piper_fast_grasp.produce_direct_train --device cuda --ppo --seed 290000 --focus --start outputs/produce_direct_01/best.npz --out outputs/produce_direct_02 --updates 128 --lr 0.000014
```
