# compliant

[项目交接](docs/CONTEXT.md) · [双机版本管理](docs/VERSIONS.md) · 查看当前状态 `./scripts/version --fetch`

当前机器人是 AgileX NERO 七轴机械臂，末端安装 AGX 平行双指夹爪。ROS 2 用于模型预览、MoveIt 规划和独立机械臂的直接控制。Fast Grasp 在 MuJoCo 中训练桌面抓取。

| 用途 | 入口 |
|---|---|
| 查看 NERO 和夹爪 | `python3 scripts/nero.py preview` |
| 离线 MoveIt 规划 | `python3 scripts/nero.py plan` |
| 实机驱动和 MoveIt | `python3 scripts/nero.py robot --side right` |
| 桌面抓取、Pose PPO 和实时训练看板 | [Fast Grasp](sim/piper_fast_grasp/README.md) |
| 查看或解析 URDF | [NERO + AGX Gripper](sim/assets/agx_arm_description/nero_with_gripper.urdf) |
| 右臂主从遥操作 | Legion 的 `./tui` 选 2 → 3 启动共用右从臂，2 → 1 或 2 → 0 启动右主臂。配置及双臂命令见[遥操作说明](dual_arm_teleop/README.md) |
| RealSense 实机预览与 FoundationPose 跟踪 | `./tui` 选 3，或运行 `./.foundationpose/preview` |
| 录制 | Legion 的 `./tui` 选 4 → 1 录制夹爪原始数据（MCAP），选 4 → 2 录制 NEXT 示范（H5） |
| [TopCam 右臂抓取](docs/NERO_TOPCAM_CENTERED_02.md) | Legion 的 `./tui` 选 7，默认 20 × 30 cm，2 只读预览，3 真机部署 |
| [NEXT 外力矩估计与右主臂反馈](docs/NERO_NEXT.md) | Legion 的 `./tui` 选 5 只读，选 2 → 2 对比力反馈 |
| 三水果抓抛 | Legion 的 `./tui` 选 8，2 为只读预览，4 为真机 r24 连续抓抛 |
| 规划与离线数据处理菜单 | `python3 scripts/project_tui.py` |
| 已有数据的离线处理 | [PiPER 数据转换](docs/03_data.md)、[ACT 训练](docs/04_training.md)、[预测检查](docs/07_rgb_act_predictions.md) |
| [TopCam 彩色内参与右臂手眼标定](camera_calibration/README.md#topcam-on-legion--realsense-d435i) | Legion 的 `./tui` 选 6。网页右上角进入「笔尖手眼标定」，使用已有 RGB 内参和 A4 板。终端按 Ctrl+C 停止并返回菜单 |
| 左右拼接双目标定 | `./camera_calibration/launch_gui.py`，另见[旧版双目鱼眼入口](docs/06_camera_calibration.md) |

Legion 的标定样本、配置和校验清单位于 `data/legion_camera_calibration/`。40 mm 方块的 OBJ、打印用 STL 和预览图位于 [sim/assets/cube_block_40mm/](sim/assets/cube_block_40mm/)。FoundationPose 的本地运行环境位于 `.foundationpose/`，从仓库根目录运行 `./.foundationpose/run` 加训练命令。上一级的 `.foundationpose` 链接供环境中已有的绝对路径使用。

`scripts/nero.py` 的 ROS 入口默认打印启动参数。环境安装见[安装说明](docs/00_installation.md)，运行方式见[启动说明](docs/01_startup.md)。历史 PiPER 数据的关节顺序和维度见[数据说明](docs/03_data.md)。

## 实机预览

Legion 负责实机部署，遥操作、控制配置和预览以 Legion 为准。仿真主线与训练看板由 5090 维护，实机记录和 NEXT 训练结果留在 Legion。两台机器独立维护 Python、CUDA、ROS 和模型权重。

顶视标定及工作区配置匹配时，预览会在黄框内自动搜索默认黑块。手动模式下按 R，左键圈选目标，右键撤回顶点，回车开始跟踪，Q 或 Esc 退出。默认使用 40 mm R3 方块，优先读取本机 `.foundationpose/models/` 下的网格，缺省时读取仓库的 [R3 模型](sim/assets/cube_40mm_R3/)。可用 `--mesh` 指定以米为单位的网格，用 `--rgbd-only` 只看彩色和深度图。

入口使用本机的 `.foundationpose/preview-env/bin/python`。Legion 使用 `preview-cuda/` 和 `tools/preview_env.sh`。[Legion 的 Utils.py 补丁](patches/foundationpose-legion-preview.patch)记录了部署机已应用的 PyTorch3D 导入和张量类型调整，重建部署环境时可在 `.foundationpose/source/` 下用 `patch -p1` 应用。

在已配置好 `.foundationpose/env`、`run`、FoundationPose 源码和权重的 5090 上，首次创建预览环境时运行以下命令。

```bash
.foundationpose/env/bin/python -m venv --system-site-packages --without-pip .foundationpose/preview-env
.foundationpose/run .foundationpose/preview-env/bin/python -m pip install --no-deps opencv-python==4.11.0.86 pyrealsense2==2.59.2.11152
```
