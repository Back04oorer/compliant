# 5090 真机主机

2026-12-17 起默认在 `zeno-5090-033` 上部署，D435i、右主臂和右从臂的 USB-CAN 直接接这台主机。Legion 保留原现场。运行菜单和控制时无需 SSH 到 Legion。

## 常用入口

`~/.local/bin/tui` 经 `~/Brian/tui` 进入 `~/Brian/compliant/tui`。运行 `tui --help` 只显示菜单。菜单启动时解析一次 `~/Brian/nero-5090/current`，本次为 `r24-20261217`。切换版本不影响已经打开的菜单。

| 入口 | 用途 |
|---|---|
| 1 | 在宿主机按序列号激活双路右臂 CAN，可能需要 sudo |
| 2 → 3 | 启动并使能标准右从臂，按 b 回遥操作菜单，再按 b 回主菜单，保留启动窗口 |
| 2 → 1 / 0 | 右主臂有 / 无力反馈 |
| 3 | 普通 FoundationPose 预览 |
| 4 → 1 / 2 | 夹爪 MCAP / NEXT 示范与 H5 录制 |
| 5 → 4 | NEXT 离线示范 |
| 6 | TopCam 标定 |
| 7 → 4 | TopCam Student 离线自检 |
| 8 → 1 / 2 / 3 | 水果 MuJoCo 仿真 / D435 只读预览 / 六件离线自检 |
| 8 → 4 | r24 真机连续抓抛，目标 200 Hz，遮挡追踪版 |

## 首次接线

- 顶视 D435i 序列号为 `947522072236`。右主臂 USB-CAN 为 `0049001D4148571320343133`，右从臂为 `002200314148571420343133`，均为 1 Mbit/s。核对适配器及其对应机械臂。运行包读取 `current/source/compliant/dual_arm_teleop/config/local.env`，标准右从臂也使用该文件。
- 可先用 `ip -br link show type can` 查看接口，再从本机桌面执行 `tui` 选 8 → 2 单独验证图像、深度、坐标和视野。相机或基座位置有变化时，重新标定并核对新部署包引用的外参。菜单 6 的标定输出在训练检出的 `data/calibration/top_rgb`，不会改写已固定的策略文件。
- 若相机 USB 节点缺少访问权限，以下命令将访问范围限定到匹配序列号的 D435i 和当前桌面会话。需现场管理员授权，重新插接相机后生效。当前未安装该规则。

```bash
cd ~/Brian/compliant
sudo install -m 0644 scripts/host5090/70-nero-d435i.rules /etc/udev/rules.d/70-nero-d435i.rules
sudo udevadm control --reload-rules
```

首次真机测试前核对抱闸、急停、接料围挡和隔离区，退出独立预览与右主臂遥操作。2 → 3 会使能，8 → 4 的 M 会移动右臂。RUN 后等待来料也会自动续抓，只能从隔离区外供料。离线测试未覆盖真实 USB 访问、总线时序、机械反馈或实际落点。

## 复核部署

```bash
cd ~/Brian/compliant
./scripts/host5090/check
```

这条命令核对 [5090 清单](../../config/candidates/5090-host-r24-20261217.sha256)、部署包的 `contents.sha256` 和软链接，随后只运行 r24 的离线策略与模拟 MIT 桥。8 → 3 的六件仿真独立使用 100 Hz。现场数据与日志不作为新版本的校验输入。历史回放和自检输出在 `~/Brian/nero-5090/current/verification/`。

本次运行包来自 Legion 工作目录，源检出为 `badf0c571c07`，5090 训练检出为 `b99fb2fc70b2`，均有未提交改动。以实际文件校验值为准。双机 Git 同步保持暂停。菜单修改前的本地备份为 `~/Brian/.backups/host5090-g12k9Sx9/old5090/`。原训练树的驱动、配置、输出和虚拟环境保留。

## 运行环境和后续更新

- `scripts/host5090/run` 使用 bubblewrap 在子进程中映射 Jazzy、驱动、固定模型和本机 GPU 环境。ROS 进程用 Python 3.12，GPU 用本机 FoundationPose Python 3.11，标定用本机 `camera_calibration/.venv`。NEXT 示范使用运行包内的 Qt 和 OpenCV。V7 无系统 ffplay 时用 OpenCV 播放。没有修改系统 Python、ROS 或启动服务。
- 部署代码在 `current/source/compliant` 和 `current/source/produce-*`。r24 依赖 J 的运行环境。`~/Brian/produce-fp-20261216` 指向同一运行包中的扩展缓存所在目录。`current/gpu` 仅在运行环境内映射。主检出仍提供 GPU 环境、资产和标定工具，请保留。
- 右从臂日志在 `~/.local/state/brian/right-follower-*.log`，NEXT 和夹爪记录在 `current/source/compliant/runs/`，各策略还可能在对应包目录下记录运行结果。保留每个版本的独立记录。
- 后续发布在 `~/Brian/nero-5090/` 下准备独立的新目录，核对策略包、配置、模型及主机依赖，更新菜单和自检中的包名、固定校验值及版本清单。确认没有在运行的任务后再切换 `current`。恢复旧版本时要一并恢复对应菜单和清单。无需修改 Legion。
