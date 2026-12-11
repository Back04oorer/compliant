# compliant

当前机器人是 AgileX NERO 七轴机械臂，末端安装 AGX 平行双指夹爪。ROS 2 用于模型预览、MoveIt 规划和独立机械臂的直接控制。Fast Grasp 在 MuJoCo 中训练桌面抓取。

| 用途 | 入口 |
|---|---|
| 查看 NERO 和夹爪 | `python3 scripts/nero.py preview` |
| 离线 MoveIt 规划 | `python3 scripts/nero.py plan` |
| 实机驱动和 MoveIt | `python3 scripts/nero.py robot --side right` |
| 桌面抓取、Pose PPO 和实时训练看板 | [Fast Grasp](sim/piper_fast_grasp/README.md) |
| 查看或解析 URDF | [NERO + AGX Gripper](sim/assets/agx_arm_description/nero_with_gripper.urdf) |
| 右臂主从遥操作 | `./tui`，配置及双臂命令见[遥操作说明](dual_arm_teleop/README.md) |
| 规划与离线数据处理菜单 | `python3 scripts/project_tui.py` |
| 已有数据的离线处理 | [PiPER 数据转换](docs/03_data.md)、[ACT 训练](docs/04_training.md)、[预测检查](docs/07_rgb_act_predictions.md) |
| 相机标定 | [Top 双目鱼眼标定](docs/06_camera_calibration.md) |
| 单目与双目标定工具 | `./camera_calibration/launch_gui.py`，安装步骤见[标定工具说明](camera_calibration/README.md) |

本机的 Legion 标定样本、配置和校验清单位于 `data/legion_camera_calibration/`。40 mm 方块的 OBJ、打印用 STL 和预览图位于 [sim/assets/cube_block_40mm/](sim/assets/cube_block_40mm/)。FoundationPose 的本地运行环境位于 `.foundationpose/`，从仓库根目录运行 `./.foundationpose/run` 加训练命令。上一级的 `.foundationpose` 链接供环境中已有的绝对路径使用。

ROS 命令默认打印启动参数。环境安装见[安装说明](docs/00_installation.md)，运行方式见[启动说明](docs/01_startup.md)。历史 PiPER 数据的关节顺序和维度见[数据说明](docs/03_data.md)。
