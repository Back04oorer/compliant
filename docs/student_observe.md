# 右臂 Student 只读推理

在 Legion 图形桌面运行 `~/Brian/compliant/scripts/student_observe`。旧版只读推理保留命令行入口。TopCam 策略预览请用 `tui → 8 → 2`。只读入口不会启动或停止 follower，不激活 CAN，也不会改变已有控制进程的状态。

程序按 USB 序列号监听已在线的右从臂 CAN，使用与右臂标定匹配的顶视 D435i。无需先回位或启动遥操作。没有新鲜的七轴、夹爪或视觉反馈时不显示预测。相机不能同时被其他预览程序独占。

1. 把黑色 40 mm R3 方块放在黄框内。窗口自动定位方块并开始跟踪，确认画面中三维框对准黑块。
2. 左侧显示实拍画面和训练区域，右侧显示实测关节、策略末端增量、目标开度、限幅后的 IK 关节增量和 MuJoCo 预测姿态。每次从实测状态重新预测一步，不累积成轨迹。右侧频率统计策略预测次数，渲染约 10 Hz。
3. “Outside training start range” 表示当前关节、夹爪开度或方块位置偏离起始范围。此时预测可能饱和，仅用于诊断。夹爪力由 `config/student_right_gripper.json` 近似映射。
4. 跟踪丢失后，程序自动在黄框中重新查找黑块。主窗口按 Q 或 Esc 退出。M、N、G、S 均无运动功能。

在无窗口的终端运行 `~/Brian/compliant/scripts/student_observe --check-inputs` 可短暂检查 RGB-D、CAN、模型加载和渲染后退出。该检查不使用虚构目标，也不进行方块推理。
