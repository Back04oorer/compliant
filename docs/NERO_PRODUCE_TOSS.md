# NERO 果蔬连续抓取与短抛 · 2026-12-15

5090 离线 MuJoCo 4.1.0。使用[果蔬场景](../sim/assets/plastic_produce/README.md)和辨识过的 NERO 七轴模型。没有调用 Legion、相机或真实控制器。每件道具暂按 20 g 建模，摩擦和夹持变形未实测。场景没有人的手，不能据此判断人手伸入运动区域补料是否安全。

## 体验

在 5090 的 `~/Brian/compliant` 运行下列命令之一。

```bash
# 自动模式，三件同桌，混合顺序循环
XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 MUJOCO_GL=glfw .venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --view

# 手动模式，空桌等待，按键补料
XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 MUJOCO_GL=glfw .venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --manual
```

手动模式按 B 加香蕉、C 加胡萝卜、L 加柠檬。可在动作途中连续按键，按输入顺序处理。三类道具共用一片区域，每类同时最多一件，重复输入同一类会排队。空格暂停或恢复，关闭窗口退出。验收失败结束本次会话，终端显示触发原因。手动按键和队列已用模拟窗口测试。5090 自动模式已打开桌面窗口验证，逐帧调用 `set_texts` 导致严重卡顿，改为事件变化时更新文字并用 `sync(state_only=True)` 同步运动状态，已恢复约 4.5 秒一件。

旧三槽版原速六件[视频](../outputs/produce_toss_01/mixed.mp4)和逐件结果 `video.jsonl` 在 5090 本地。自动模式每三件随机排列且相邻两件不同。每次通过验收后，模拟外部取走盘中道具，再把同类道具放回空位。机械臂、其他道具、夹爪延迟和仿真时钟延续。盘中不会累积，未覆盖任意堆叠或同类多件并排。

## 当前默认布局 · 三件共用一块 30 × 40 cm 桌垫

[原速四件视频](../outputs/produce_shared_01/shared.mp4)。自动循环、手动补料、训练和评估共用[同一个采样器](../sim/piper_fast_grasp/produce_layout.py)。香蕉、胡萝卜、柠檬各一件，初始放置和每次补料都从整块桌垫选位置。桌垫中心为基座坐标 (−410, −15) mm，X 从 −560 到 −260 mm，Y 从 −215 到 185 mm。尺寸表示桌垫外边界。物体本身有长度，还要留出夹爪下探间隙，所以物体中心不会覆盖整个矩形。

- 依次放置三个物体，随机化顺序、位置和朝向。沿物体长轴的角度候选为 ±1 rad 及其反向，再筛除不适合当前腕部角度和臂展的摆位。翻转 180° 时保留物体局部抓点，利用夹爪的对称性减少转腕。反向胡萝卜的长端容易碰盘沿，将抛出准备点高度从 171 提至 212 mm。
- 依据可见模型外接矩形、手指开合范围留出间隙，桌垫边缘留 7 mm，物体之间和相邻夹爪与物体之间留 9 mm。手动模式也为暂未入场的类别预留空间。摆位不覆盖叠放或互相压住。
- 补料保留其余两件的位置，优先选与原位相距至少 75 mm 的候选。若余地有限，取该批中移动距离最大的可行候选。连续五批无可用点时沿用上次预留位置。
- 复用三槽版参数和抓取顺序生成器，未重训。使用仿真真值和接触判据。种子 63000–63007 的 8 组每组连续 100 件均完成，香蕉 269/269、胡萝卜 266/266、柠檬 265/265，单件用时中位数 4.49 秒。按同一会话同类道具前后两次放入的 XY 比较，776 次中 775 次改变位置，中位距离 81.5 mm。结果保存在 `outputs/produce_shared_01/holdout/candidate.json`。手调对照 8 组均提前退出，实际通过 76/84。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --evaluate --seed 63000 --sessions 8 --count 100 --out outputs/produce_shared_repeat
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --seed 30009 --count 4 --video outputs/produce_shared_repeat/shared.mp4
```

## 方法与判据

[代码](../sim/piper_fast_grasp/produce_toss.py)使用仿真物体类别、位置与朝向，按逆运动学接近、下探、闭爪、抬起、转向、短抛和回位。夹爪以 76 ms 响应、额外一拍延迟和 160 mm/s 目标开度变化上限近似。接触力和重力驱动物体，没有将物体绑定到夹爪，也没有直接设置飞行速度。训练沿用固定的动作阶段，未接入 V7-J、PPO、受推恢复或视觉检测。

每类用交叉熵法搜索三个局部抓点偏移、闭爪开度、摆角、摆动时长和开始张爪的时刻。5 代 × 16 组参数 × 每代 5 个同批摆位 × 3 类，共 1,200 次，种子 19200–19224。得分考虑双指抬升、离爪后向接料盘移动的距离、验收和触盘位置。对照使用原演示抓点和统一的手调短抛参数，见 `INITIAL`。[训练参数](../sim/piper_fast_grasp/produce_toss.json)的 SHA256 为 `3da6a6447aae80f3436d3c7ccfb639334378fe7e8e063e39434f27cbcf017edc`，重训得到相同文件。

旧版加 `--lanes` 复现。每次会话随机分配三个槽位，Y 中心为 −160、−17、126 mm。每次补料 X 在 −442 至 −388 mm 内，Y 另加 ±8 mm，朝向在 ±0.16 rad 内，物体落稳后读取姿态。物理步长 1 ms，控制与验收每 10 ms 采样。

- 双指同时承力且无其他支撑，抬升至少 100 mm。开始张爪前最近 25 ms 内仍需有双指承力。
- 离爪后至首次受力接触至少 90 ms，沿接料盘方向移动至少 65 mm。先碰到盘外物体、重新碰指或接触盘外物体均失败。
- 最后 250 ms 碰撞凸包的水平范围须在盘内，软接触允许 0.5 mm 穿入。末帧须由盘底支撑，七轴回位最大误差不超过 0.03 rad，夹爪开度误差不超过 3 mm。验收以控制采样为准，未逐毫秒审计接触。

## 三槽版留出结果

每组从同一姿态开始，只在组首重置。一次失败即停止该组，成功件数的分母为实际尝试次数。对照与训练版按相同种子和顺序测试。

| 会话 | 手调完整通过 | 训练后完整通过 | 手调成功件数 | 训练后成功件数 |
| --- | ---: | ---: | ---: | ---: |
| 30000–30011，每组 30 件 | 4/12 | 12/12 | 156/164 | 360/360 |
| 40000–40002，每组 100 件 | 1/3 | 3/3 | 185/187 | 300/300 |

30 件组每类 120 件。训练后单件中位耗时 4.49 秒，含回位，不含初次摆放。双指抬升中位数 145 mm，离爪至首次接触中位数 150 ms，期间沿盘方向移动中位数 142 mm。两批手调中断均为柠檬未满足盘内判据。

另用 51000–51143 做独立单件配对试验。随机方向的水平定位误差只施加于规划输入，物体实际位置不变。所有非零误差档同时叠加 ±3° 偏航误差。每档 144 件，未模拟图像、遮挡或物体识别错误。

| 水平偏差 | 香蕉 | 胡萝卜 | 柠檬 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 0 mm | 50/50 | 51/51 | 43/43 | 144/144 |
| 2 mm | 50/50 | 51/51 | 43/43 | 144/144 |
| 5 mm | 50/50 | 51/51 | 43/43 | 144/144 |
| 10 mm | 50/50 | 50/51 | 34/43 | 134/144 |
| 15 mm | 50/50 | 49/51 | 27/43 | 126/144 |

## 复现三槽版

原始记录在 `outputs/produce_toss_01/`，含 `train.json`、`candidate.json`、`baseline.json`、`endurance/`、`stress_full/`。以下命令从仓库根目录运行。

```bash
out=outputs/produce_toss_repeat
export OPENBLAS_NUM_THREADS=1
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --lanes --train --out "$out"
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --lanes --evaluate --policy "$out/policy.json" --out "$out"
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --lanes --evaluate --policy "$out/policy.json" --out "$out/endurance" --seed 40000 --sessions 3 --count 100
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --lanes --stress --policy "$out/policy.json" --out "$out/stress_full" --seed 51000 --sessions 144
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.produce_toss --lanes --video "$out/mixed.mp4"
.venv-lift/bin/python -m pytest -q tests/test_produce_toss.py tests/test_plastic_produce.py tests/test_plastic_lemon.py tests/test_fast_grasp.py
```
