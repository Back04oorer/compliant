# NERO 双臂遥操作

两台主臂分别控制左右两台从臂。使用本机 `~/zeno_nero` 中的 AgileX NERO v112 双臂和夹爪预设，包含 ROS 2 驱动、SDK 和重力补偿模型。无需相机。[相机标定工具](../camera_calibration/README.md)单独使用。

首次检出时，将 [接线模板](config/local.env.example) 另存为 `config/local.env`，按本机接线配置。已有配置请保留，该文件由本机管理。

## 右臂 1 对 1

右侧 1 对 1 的主臂和从臂都使用 MIT。主臂保留原有的力反馈；从臂以主臂关节角为目标，并叠加重力补偿。从臂沿用驱动默认的 J1–J7 增益，Kp 为 `[8, 8, 8, 8, 6, 5, 3]`，Kd 为 `[0.8, 0.8, 0.8, 0.7, 0.5, 0.4, 0.3]`。该模式没有设定末端碰撞力上限。

在 `compliant/` 目录运行 `./tui`。原来的 `Brian/tui` 也指向同一菜单。

1. 在终端一选 **1. 激活 CAN 口**。程序按序列号核对两路右臂接口，按配置的波特率启用 CAN，然后返回主菜单。此步不会启动机械臂驱动。
2. 在同一终端选 **2. teleop → 1. right follower**，确认右从臂已连接、使能后保持终端运行。
3. 新开终端输入 `tui`，选 **2. teleop → 2. right leader**。右主臂和夹爪输入用于控制右从臂。两个角色分别运行，子菜单按 `b` 可返回。
4. 结束前把机械臂放到有支撑的姿态，在各自终端按 Ctrl+C 停止驱动。

适配器序列号以本机 `config/local.env` 为准。端口名由程序在启动时解析。

## 双臂模式

1. 给四台臂上电，接好 USB-CAN。用 `ip -br link show type can` 查看接口，对照物理接线编辑 `config/local.env` 的四个名称。左主、左从、右主、右从各占一条总线。默认速率为 1 Mbit/s。
2. 在本目录运行 `./teleop check`。它只读取接口、核对映射并报告 UP/DOWN。软件无法仅凭接口名判断实际接的是哪台臂。
3. 确认主从初始姿态适合跟随、臂周围留有空间。在终端一运行 `./teleop follower`，等左右从臂都已连接并使能。保持终端运行。
4. 在同一目录打开终端二，运行 `./teleop leader`。左右主臂分别驱动同侧从臂，夹爪按开度跟随。角色启动时会按配置启用该角色处于 DOWN 的接口，可能提示输入 sudo 密码。
5. 结束前先将机械臂放到有支撑的姿态。两个终端分别按 Ctrl+C，并等待退出。

右从臂已按 USB-CAN 序列号绑定。在配置中使用 `serial:002200314148571420343133`，启动时会查找该适配器当前的接口名；找不到或匹配多路时停止启动。重新插拔后请重新启动遥操作。绑定跟随适配器，请保持它与右从臂的 CAN 线对应。

## 重新构建与检查

本机已从本目录构建。换机器时使用 Ubuntu 24.04、ROS 2 Jazzy Desktop、系统 Python 3.12、colcon 和已初始化的 rosdep。运行 `./scripts/build_ros2.sh` 安装 ROS 包声明的依赖并构建。已装好依赖可运行 `./scripts/build_ros2.sh --build-only`。移动目录后从源码重新构建，不要迁移旧的 build、install、log。

离线测试在本目录运行 `source scripts/env/pure_teleop_env.sh` 后执行 `/usr/bin/python3 -m unittest discover -s tests -v`。测试包含四路接口到 ROS 命名空间的映射、CAN 启用逻辑和夹爪反馈解码。来源和许可见 NOTICE.md。
