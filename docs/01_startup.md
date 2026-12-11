# NERO 启动

ROS 2 Jazzy 环境需要 AgileX 的 `agx_arm_description`、`agx_arm_moveit` 和 `agx_arm_ctrl`。在已加载工作空间的终端运行下列命令。预览和规划使用模拟关节状态。

```bash
source /opt/agx_ws/install/setup.bash
python3 scripts/nero.py preview --execute
# 或在独立终端启动 MoveIt 规划演示
python3 scripts/nero.py plan --execute
```

实机控制按左右臂分别启动，每个实例使用独立 namespace 和 SocketCAN 接口。在宿主机按实物核对 USB-CAN 映射，填写 `config/hardware.local.json`，将 `arm_type` 设为 `nero`，核对后设置 `hardware_reviewed=true`。

```bash
cp -n config/hardware.example.json config/hardware.local.json
python3 scripts/setup_can.py --list
python3 scripts/setup_can.py --config config/hardware.local.json
# 已核对命令和两路映射后初始化接口
python3 scripts/setup_can.py --config config/hardware.local.json --check-drivers-stopped --execute
python3 scripts/nero.py robot --side right
python3 scripts/nero.py robot --side right --execute
```

单臂也可以直接使用已配置的 SocketCAN 接口，把实际名称填入对应侧。驱动启动时自动使能关闭。按照官方驱动说明确认状态并使能，随后可通过 MoveIt 执行。在装有两台 NERO 时可另开终端以 `--side left` 启动第二台。

[AgileX 驱动和 CAN 文档](https://github.com/agilexrobotics/agx_arm_ros/tree/747d0722074d4cebc095d8d44f3ef68d2023ba6f) · [MoveIt 和夹爪规划组](https://github.com/agilexrobotics/agx_arm_ros/tree/747d0722074d4cebc095d8d44f3ef68d2023ba6f/src/agx_arm_moveit)

## TUI selection and input

`python3 scripts/project_tui.py` 提供模型预览、规划、控制、相机和离线数据入口。`--execute` 启动所选命令。数据选择器支持列表、筛选、输入路径和取消。
