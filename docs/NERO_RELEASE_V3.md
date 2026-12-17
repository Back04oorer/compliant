# 右从臂变力松手识别 V3.0 · 2026-12-15

5090 上的离线候选。[模型](../outputs/nero_release_v3_01/best.pt) · [对比图](../outputs/nero_release_v3_01/comparison.png) · [训练曲线数据](../outputs/nero_release_v3_01/history.jsonl) · [真机历史窗口输出](../outputs/nero_release_v3_01/shadow.json)

目标是在人减轻推力但仍接触时推迟增硬。模型只估计有无外力和力的大小，未学习直接输出电机指令。固定目标、空载、KP 35% 是训练条件。模型输入包括目标角、关节误差、20/100/300 ms 角度差分速度和速度差、相对第一帧的电机力矩变化。首帧应平稳且无外力。MuJoCo 施加在 gripper_base 质心的力仅供物理引擎和训练标签使用。仿真关闭场景碰撞，零外力不代表人手离开。

## 训练和选模

- [生成器](../scripts/next_nero/release_data.py) 使用 100 Hz、每条 512 帧。随机化增益、摩擦、力矩偏置与噪声，覆盖部分减力、斜坡、保持、振荡、反向、停顿和随机方向。使用原有 1000 姿态库，索引 480 至 999 训练，384 至 479 验证，256 至 319 主测试，320 至 383 额外测试。主测试沿用上一轮推力曲线以便比较，新姿态与训练、验证无交集。姿态库来自同一批记录。
- [网络](../scripts/next_nero/release_model.py) 为四层单向 GRU，每层 512 隐藏单元，共 6,657,410 参数。双输出分别预测外力存在的 logit 和 log(1 + 力的模长)。按外力是否非零分类，另用 Smooth L1 训练力大小。AdamW，批量 128，随机裁剪 224 帧，前 24 帧预热。训练 5632 条、验证 512 条，合计 3,145,728 帧。24 轮中第 19 轮验证损失最低。
- 验证跳过开头 40 帧。以 0.5 二分类时，受力帧漏判率 2.00%，至少 1 N 时 0.40%，无外力帧误判为带力 1.14%。力大小平均绝对误差 0.461 N。连续帧有相关性。
- [闭环](../scripts/next_nero/release_eval.py) 在 Legion V2.1 控制器的增硬入口增加条件，连续 12 帧有力分数低于 0.20 才允许启动或重试，持续不确定时放弃本轮。原程序继续使用 NEXT 残差、关节外偏判断及原 KP/KD 曲线。新模型不判断已经增硬后的再次接触。控制器按 100 Hz 理想采样运行，没有复现 CAN、200 Hz 执行延迟和主臂抖动。

## 结果

[主测试数据](../outputs/nero_release_v3_01/eval_256_12/summary.json) · [运动规则](../outputs/nero_release_v3_01/eval_256_12/trend.json) · [不规则施力](../outputs/nero_release_v3_01/stress.json)

每种主测试使用相同的 64 组姿态、方向和配对噪声。表中统计非零外力期间 KP 从 35% 开始提升的回合。同一回合只计一次。末列是最后完全卸力 2 秒后夹爪中心到初始位置的距离中位数，包含未回位的回合。

| 推力曲线 | V2.1 | 运动规则 | GRU | GRU 偏差 mm |
|---|---:|---:|---:|---:|
| 单次 10 N | 0 | 0 | 0 | 4.64 |
| 1.5 秒卸力 | 23 | 0 | 0 | 3.98 |
| 3 秒卸力 | 46 | 0 | 5 | 4.12 |
| 降至 3 N 保持 1.3 秒 | 19 | 0 | 0 | 4.46 |
| 反复加减力并停留 | 52 | 6 | 1 | 4.75 |
| 正弦变化 | 0 | 0 | 0 | 5.42 |
| 正反推拉 | 11 | 0 | 0 | 2.22 |
| 间隔约 0.8 秒再推 | 0 | 4 | 0 | 4.77 |
| 合计 / 512 | 151 | 10 | 6 | 4.42 |

三版合并各自 512 个回合的两秒偏差中位数依次为 4.26、4.47、4.42 mm，P95 为 8.37、8.23、8.33 mm。三版均无关节位置越界，另加 64 组无力对照均未启动。GRU 在反向组有 1 次全程未启动。3 秒慢卸力的 5 次提前增硬重叠力均不超过 0.6 N。反复加减力的 1 次重叠力最高达 9 N。

**再次受推与提前启动分开看。** 间隔约 0.8 秒再推时，增硬可能已经启动。V2.1、运动规则、GRU 分别有 63、57、52 组与第二次外力重叠。GRU 组的重叠时长中位数 75 ms，最大 600 ms。当前网络没有解决增硬过程中的接触判断。

[额外实验](../scripts/next_nero/release_stress.py) 另用 64 个姿态，在 5.2 秒内连续变力并叠加标准差 0.05 N·m 电机噪声。方向固定时，和外力重叠的回合从 V2.1 的 44 组变为 GRU 的 13 组，方向同时转动时从 53 组变为 29 组。其中重叠时外力至少 1 N 的回合分别由 22 降到 2、39 降到 3。附加实验仍存在漏判，尤其在接近零的力下。

## 真机边界

[历史回放](../scripts/next_nero/release_replay.py) 使用 Legion 的 20261215_161159_4bukRX。按每个原增硬时刻回看连续、目标差不超过 0.001 rad 的窗口，使用该时刻的目标作为固定参考。四次输出分数约 0.966、0.999、0.983、0.998，均会暂缓。这些窗口的第一帧可能已经带力，且没有松手真值。回放只检查原启动时刻，无法判断是否随后会放行。下一步需要同步采集明确标注的轻触、持续受力、完全卸力和二次受力片段，校准传感器偏置与初始参考。该版本未部署。

## 复现

在 5090 仓库根目录，保留本地姿态库、NEXT 模型及实验目录中的两个控制器快照。若要重新训练，先在独立实验副本中运行以保留已选权重和日志。真机历史回放还需要该目录中的 legion_161159.npz。

```bash
source .foundationpose/tools/preview_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/next_nero/vendor:$PWD/dual_arm_teleop/scripts"
py=.foundationpose/preview-env/bin/python
"$py" -B -m next_nero.release_data
"$py" -B -m next_nero.release_model
"$py" -B -m next_nero.release_eval
"$py" -B -m next_nero.release_eval --trend --workers 4
"$py" -B -m next_nero.release_stress
"$py" -B -m next_nero.release_replay
"$py" -B outputs/nero_release_v3_01/plot.py
"$py" -B -m unittest discover -s tests -p 'test_nero*.py'
```

模型 SHA-256 为 `1095f56173dd7e8a54fa656f844b7fef9f7cdb6e809a70777f1812a8a773bcfb`。
