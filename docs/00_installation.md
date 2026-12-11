# NERO 安装

本仓库的 NERO 镜像基于 ROS 2 Jazzy，包含 AgileX 驱动和 MoveIt。构建环境需要 Docker、网络以及可用的 ROS 软件源。

```bash
docker build -f docker/Dockerfile.ros -t compliant-nero .
docker run --rm -it --network host -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$PWD:/opt/compliant" compliant-nero
source /opt/agx_ws/install/setup.bash
```

RViz 使用宿主机的 X11 显示授权。CAN 接口在宿主机配置。也可按 [AgileX 安装说明](https://github.com/agilexrobotics/agx_arm_ros/tree/747d0722074d4cebc095d8d44f3ef68d2023ba6f) 构建原生 ROS 2 工作空间。模型预览和控制命令见[启动说明](01_startup.md)。

处理已有 ROS 1 相机数据时，可单独构建 `docker/Dockerfile.ros1-data` 为 `piper-ros-noetic:local`，供 `docker/Dockerfile.inference` 使用。

## 3. 独立训练环境

在训练主机准备 Python 3.10–3.12、venv、编译工具、FFmpeg 共享库和 NVIDIA 驱动。
例如 Ubuntu 22.04（Python 3.10）：

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv python3.10-dev build-essential ffmpeg git
python3 scripts/setup_environment.py training --python python3.10
python3 scripts/setup_environment.py training --python python3.10 --execute
source .venv-training/bin/activate
python scripts/check_training_env.py --cuda
```

默认建立全新的 `.venv-training`，不修改现有环境；已存在则拒绝覆盖。
安装 Torch 2.10.0 / Torchvision 0.25.0（CUDA 12.8 wheel）、TorchCodec 0.10.0、
LeRobot 0.4.4 和训练依赖，执行 `pip check` 与基础导入检查。
Ubuntu 20.04 系统 Python 3.8 不能用来训练；在另外的训练主机/容器或自行准备的 Python 3.10 环境运行。
TorchCodec 依赖 FFmpeg 共享库，只有静态 ffmpeg 命令行程序并不一定足够。
不自动安装/升级 NVIDIA 驱动；若驱动与 wheel 不匹配，先查 PyTorch 官方兼容信息。
`--torch-index` 可显式改用该 Torch 版本实际支持的官方 wheel 源。

本次发现旧训练依赖 `numpy<2` 与 LeRobot 引入的 rerun-sdk、OpenCV 冲突，
已按本机训练环境修正为 NumPy 2.2.6。**ROS 仍使用独立的系统 NumPy，不能混装。**
核心版本固定，间接依赖尚未全量锁定；依赖解析通过不等于真实训练 smoke 通过。
DINO/DeFM/FastFS 外部源码和许可受限权重仍按
[外部资源指南](../training/docs/external_dependencies.md) 准备。
安装成功后按 [训练指南](04_training.md) 用自己的数据跑真实 `--smoke`，再开长训练。
