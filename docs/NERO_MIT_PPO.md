# NERO 右臂 MIT PPO 从头训练

2026-12-14，5090，MuJoCo 3.3.7，Torch 2.8。训练和复核均在仿真中完成。Legion 的 v5 离线候选、在线控制器和权重校验值均未切换。

## 训练设置

[训练程序](../sim/piper_fast_grasp/mit_ppo.py)随机初始化策略和价值网络，使用 PPO 裁剪目标与 GAE。没有加载旧策略、动作标签或演示轨迹。复用 [MIT v5](NERO_MIT_STUDENT_V5.md) 的 12 维观测、50 Hz 实测状态 IK、夹爪接口和 [七轴辨识动力学](NERO_MIT_SYSID_SESSIONS.md)。`profile` 表示推理接口，导出权重额外标记 `algorithm=PPO`。策略只看带定位偏差的初始物体平面位姿、机械臂和夹爪反馈及历史。仿真真值用于奖励和复核。

策略在每个控制周期同时给出 XYZ 位移、偏航和夹爪开度。高斯采样的单位换算在导出时并入末层权重，IK 直接接收米和弧度。不设 XYZ 动作上限，没有手写开闭爪或抬升时序。保留 v5 的关节行程、夹爪变化率、空夹中止和几何检查。

正式实验 03 使用种子 121445，每轮 24 个回合，每个回合最多 144 步（2.88 秒）。摆位范围从 40% 逐步增加至全范围，定位偏差 0–10 mm。奖励包含位置和角度对齐、指面包围、双指夹持、抬升、稳持和用时。提前完成奖励随用时缩短而增加，2 秒内另有奖励。采样时逐步加入路径偏差、方块侧移的代价及高处静止的奖励。路径代价按末端位置插值估计，不改写动作。每 10 轮在 212000–212011 上关闭探索，按部署侧的逐段正运动学检查选权重，优先比较完成率，再比较 2 秒内完成率。

[可选 C 采样器](../sim/piper_fast_grasp/mit_ppo_step.c)调用同一 MuJoCo 动态库，每个动作仍有 20 次 1 ms 物理仿真和接触检查。四条 v5 记录逐步重放，关节和方块的 qpos 与 Python 版完全一致，接触、稳持计时和结束判定一致。重放只用于校验采样器。最终报告由原 Python 仿真器独立复核，使用 1 kHz 轨迹验证持续双指夹持、脱离支撑面、抬高 20 cm 和稳持 1 秒，位置范围不超过 3 mm，排除碰桌和顶压。

## 实验记录

5090 的 `outputs/pose_student/mit_ppo_121443_01/` 至 `_03/` 分别保留各轮实际代码、运行配置、训练曲线和检查点。三轮分别从随机权重开始。01 在 1,392,984 步提前停止，验证中双指已夹住但未抬起。02 增强抬升奖励并调整探索，训练 2,402,056 步。该轮简化验证最好的 900,176 步权重完成 9/12，接入逐段检查后 12 组均因下探偏离被拦截。03 从相同种子重新开始，将路径检查纳入选模。

03 训练 2,400,315 步，按验证结果选中第 1,192,063 步。对应 `student.pt` 的 SHA-256 为 `49a47e6219b3fce5bee5be16191911b27d773ec419e8100452687774c6594731`。在 212000–212011 上通过 11/12，扩大到 212000–212031 后通过 23/32。独立 214000–214095 复测中，10 组指令预计碰桌、5 组触发空夹中止、2 组下探偏离，另有 1 组顶压。

04 只从本次 03 的 PPO 权重继续训练策略，重新初始化价值网络和优化器。采样时也检查 IK 终点是否碰桌，提高提前稳持的奖励，减小持续悬空获得的奖励和探索噪声。用 212000–212023 选权重。04 的步数仅计追加训练。默认训练入口仍从随机权重开始，`--refine-ppo` 拒绝没有 PPO 标记的旧权重。

04 追加 621,208 步，24 组验证中最高完成 20 组，选用第 94,552 步。5090 目录为 `outputs/pose_student/mit_ppo_121443_04/`。推理文件 `student.pt` 的 SHA-256 为 `d0aef7cec3d90e26f07f202d0ca64f2998d35747a093add7b549d31781ee8f97`。训练末轮另存为 `latest.pt`。

## 冻结策略复核

常规复核最多 9 秒。时间列为各自成功组的中位数，从第一条动作开始计时。部署流程模拟另加启动黄框、30 Hz 视觉判定和固定末条目标再保持 1 秒。最后一列分母包含未启动的摆位。所有数据均来自仿真。

| 策略与摆位 | 常规完成 | 抬到 20 cm | 含稳持完成 | 模拟部署启动 | 模拟部署通过 |
|---|---:|---:|---:|---:|---:|
| v5 对照，214000–214095 | 96/96 | 1.695 s | 2.817 s | 93 | 92/96 |
| PPO 03，同批 | 78/96 | 0.799 s | 2.150 s | 93 | 75/96 |
| PPO 04，同批 | 89/96 | 0.796 s | 2.155 s | 93 | 85/96 |
| PPO 04，同批加扰动 | 82/96 | 0.830 s | 2.191 s | 93 | 77/96 |
| PPO 04，215000–215095 | 83/96 | 0.807 s | 2.163 s | 86 | 72/96 |

两批初始摆位和定位偏差逐条与 v5 核对。第一批 04 的 89 组成功样本中，v5 抬升和完成中位数分别为 1.699 和 2.817 秒，PPO 有 87 组更快。达到高度后至合格稳持窗口开始的间隔中位数为 0.357 秒。最快完整完成为 2.073 秒，两批共 192 组均未在 2 秒内完成。04 的 7 组失败中有 2 组顶压、2 组触发空夹中止、2 组下探偏离、1 组预计碰桌。加入 ±0.015 rad 起姿扰动、位置量化和 5 ms 延迟后，触发空夹中止增至 11 组。不能由该中止判定实物是否夹空。

第一批最大关节目标与反馈差 0.470 rad，峰值反馈速度 4.324 rad/s，v5 分别为 0.276 rad 和 2.359 rad/s。真实跟踪、接触、指令桥时延和实抓成功率尚未验证，未将 PPO 设为部署基准。

04 的 `rollouts/` 下保留 50 Hz 原速对比。摆位 214067 接近两策略的完成中位数，v5 用时 2.816 秒，PPO 用时 2.162 秒。摆位 214054 是此前 v4 与 v5 比较所用摆位，v5 用时 2.821 秒，PPO 用时 2.589 秒。两段都在各自达标后定格。

## 100 Hz 策略对照 · 2026-12-14

Legion 当时运行的右从臂为 `mit_gravity`，控制和状态发布参数均为 200 Hz。只读订阅 `/slave_right/joint_states_single` 约 7 秒，窗口 500，实收约 200 Hz。这只验证了 ROS 发布频率。电机内部更新频率、反馈内容是否逐帧更新和新目标接收频率未测。[NEXT 的辨识记录](NERO_MIT_SYSID_SESSIONS.md)按 100 Hz 采样。原 PPO 04 每 20 ms 更新一次 IK 目标，本次候选每 10 ms 一次，名义上对应两个从臂周期。保持相机 30 Hz、物理 1 kHz 和原七轴拟合参数。

训练入口新增 `--control-hz 100`。老权重缺少频率时按 50 Hz 加载，仿真器及部署流程模拟均读取权重频率。每个动作对应 10 次物理步，历史位移按速度换算，夹爪保持 0.16 m/s，单周期 1.6 mm。连续代价和折扣按物理时间换算，默认训练回合 2.88 秒，复核最多 9 秒，合格稳持仍需 1 秒。原生采样器需重新编译。Legion 启动脚本仍校验原 v5 权重，未切换候选。

先冻结 04 网络，仅更换策略频率和对应时间换算，目录为 `outputs/pose_student/mit_ppo_121443_100hz_frozen/`。再从同一 04 纯 PPO 权重续训 842,470 步，使用 212000–212023 验证集选出第 43,626 步，未使用 BC 或演示。结果在 `outputs/pose_student/mit_ppo_121443_100hz_01/`，`student.pt` 的 SHA-256 为 `06dc2e7da23fbad811e0e8c229d9f8cb7ec6cb6abcd88b324fe3e6d6ebb77f85`。下表时间列仅统计成功回合。部署流程模拟使用本地模拟回执，未计入 Legion 计算、通信延迟及独立全臂网格检查。

| 摆位与策略 | 完成 | 抬到 20 cm | 含稳持完成 | 模拟部署通过 |
|---|---:|---:|---:|---:|
| 214000–214095，04 50 Hz | 89/96 | 0.796 s | 2.155 s | 85/96 |
| 同批，冻结 04 改为 100 Hz | 82/96 | 0.757 s | 2.094 s | 未测 |
| 同批，100 Hz 续训 | 80/96 | 0.759 s | 2.100 s | 74/96 |
| 同批加扰动，04 50 Hz | 82/96 | 0.830 s | 2.191 s | 77/96 |
| 同批加扰动，100 Hz 续训 | 89/96 | 0.793 s | 2.141 s | 82/96 |
| 215000–215095，04 50 Hz | 83/96 | 0.807 s | 2.163 s | 72/96 |
| 同批，100 Hz 续训 | 84/96 | 0.776 s | 2.110 s | 70/96 |

两批常规场景逐条核对初始摆位和偏差。50 Hz 完成 172/192，100 Hz 续训完成 164/192。两者都成功的 158 组中，100 Hz 有 137 组更快，逐组缩短用时的中位数为 43 ms，首次达到 20 cm 提前 32.5 ms。两版均无 2 秒内完成。扰动同时包含起姿 ±0.015 rad、位置量化和 5 ms 指令延迟，无法单独归因于延迟。

### Legion 离线计时

从首批 100 Hz 续训轨迹每隔 8 组抽取一条，共 12 条、2,595 个目标。Legion 仅在内存中加载仿真数组，使用 v5 推理依赖，按 10 ms 折算速度特征。重算动作和七轴目标与保存值最大绝对差小于 2e-14。两侧各自离线计时，未发真机指令。

| 计算项 | 样本数 | 中位数 | P95 | 超过 10 ms |
|---|---:|---:|---:|---:|
| 策略推理与 IK | 2,595 | 0.77 ms | 0.88 ms | 0 |
| 推理侧 MuJoCo 逐段检查 | 2,595 | 3.05 ms | 26.33 ms | 854 |
| 桥侧全臂网格逐段检查 | 2,585 | 1.60 ms | 17.90 ms | 572 |
| 桥侧 6 进程离线对照 | 2,585 | 1.59 ms | 7.85 ms | 55 |

全臂检查有 10 个目标因桌面间隙不足被拒绝，涉及 7 条轨迹，耗时统计剔除了这 10 个目标。并行对照保持原采样点、间隙和检查对象，逐条判定与串行一致，未接入运行代码。按相同目标相加估算，常规串行两侧计算有 1,000/2,585 超过 10 ms，未含图像显示、ROS、CAN 和回执。无法保证真机稳定 100 Hz。原始记录为续训目录中的 `infer_legion.json`、`sweep_legion.json` 和 `sweep_parallel.json`。

## 复现

在仓库根目录选用安装了上述版本及本项目仿真依赖的 Python。下面用环境中的 C 编译器构建可选加速库。省略编译和 `--library` 参数可直接用 Python 采样。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=outputs/pose_student/mit_ppo_121443_repeat
mkdir -p "$out"
mj=$(python -c 'from pathlib import Path; import mujoco; print(Path(mujoco.__file__).parent)')
"${CC:-cc}" -shared -fPIC -O3 -Wall -I"$mj/include" sim/piper_fast_grasp/mit_ppo_step.c \
  "$mj/libmujoco.so.3.3.7" -Wl,-rpath,"$mj" -lm -o "$out/step.so"
python -m sim.piper_fast_grasp.mit_ppo --output "$out" --library "$out/step.so" \
  --seed 121445 --steps 2400000 --workers 12 --episodes 24 --horizon 144 --validation 12 --eval-every 10
base="$out"
out="${base}_refine"
python -m sim.piper_fast_grasp.mit_ppo --output "$out" --library "$base/step.so" \
  --refine-ppo "$base/student.pt" --seed 121446 --steps 620000 --lr .00038 \
  --workers 14 --episodes 36 --horizon 144 --validation 24 --eval-every 12
args=(--source outputs/mit_sysid/grasp_open_first_121443/legion \
      --fit outputs/mit_sysid/next_20261214_121443/fit.json --output "$out" --workers 13)
python -m sim.piper_fast_grasp.train_mit_student audit --trace "${args[@]}"
python -m sim.piper_fast_grasp.train_mit_student stress "${args[@]}"
python -m sim.piper_fast_grasp.mit_trial_eval "${args[@]}"
python -m sim.piper_fast_grasp.mit_trial_eval --stress "${args[@]}"
```

第二批 215000–215095 的复核脚本为 04 目录中的 `fresh.py`，放在要复核的权重目录下，从仓库根目录运行。各批次 JSON 的默认抬升中位数统计全部达到目标高度的回合。表内仅计通过全程复核的回合。

100 Hz 续训使用同一编译命令构建的新库。完成后可对新目录重复以上四条复核命令，第二批使用 100 Hz 续训目录下的 `fresh.py`。

```bash
out=outputs/pose_student/mit_ppo_121443_100hz_repeat
python -m sim.piper_fast_grasp.mit_ppo --output "$out" --library "$base/step.so" \
  --refine-ppo outputs/pose_student/mit_ppo_121443_04/student.pt --control-hz 100 \
  --seed 121447 --steps 840000 --eval-every 8 --episodes 24 --workers 12 --validation 24 --lr .00028
args=(--source outputs/mit_sysid/grasp_open_first_121443/legion \
      --fit outputs/mit_sysid/next_20261214_121443/fit.json --output "$out" --workers 6)
```
