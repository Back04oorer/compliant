# r20 真机包 · 2026-12-17

## Legion · 9 → 4 右从臂 r20 · 2026-12-17

新开 `tui` 后 9 → 4 显示“真机连续低弧线 r20 · 200 Hz · 反馈延迟补偿”。9 → 2 不变。保留 r19 目录，旧菜单和测试备份在 `~/Brian/.backups/tui-produce-r20-7ejds2ee`。新包 `~/Brian/produce-speed-real-20261217-r20-oqiYpl`，只做离线自检可在新包内执行 `BRIAN_SPEED_PIN=2e0d98cbec34a8f440447c8131d057f87f5ef2e6b8dcdc0f31dbac2f54ac72bb ./scripts/student_right offline`。菜单清单在 Legion 的 `config/candidates/legion-hz200-r20-tui-20261217.sha256`，输入清单在 5090 的 `config/candidates/legion-hz200-r20-inputs-20261217.sha256`。双机同步暂停。

r20 将七轴与夹爪目标更新到 200 Hz，抓取阶段和重试按 100 Hz 演进。原限值、逐条回执、空区等待和隔离供料条件保留，夹爪步长为 0.8 mm。新增日志字段 `publish_started` 对应桥接开始发送调用，`monotonic` 为接受回执后记录时刻。挂起或回执异常时仍请求保持。未重启现有 follower，部署时未开相机、未发送真机指令。M 会移动右臂，RUN 后稳定目标自动触发，空区也禁止进入工作区和落点区。

Legion 8 组 4,092 条模拟 MIT 指令及保持回执通过。菜单切换前后各 7 项模拟测试通过。模拟回执编号错误、目标不一致、过期和停止请求均转入保持。Legion 单件内存计时 338 条，平均 199.66 Hz，间隔 P95 为 5.66 ms。未包含现场视觉、ROS 和 CAN 往返，实际频率待看 `target_timing`，特别关注柠檬合爪和试提阶段的开度差。

## 复核流程

[原训练说明](README.md)与训练代码仍保留离线接口。新的[真机适配器](runtime.py)从实测反馈、已接受指令及其回执时间，按与训练时相同的特征生成修正。每两个输出只推进一次试提、张爪和重试记忆。仅在动作编号、八维目标和回执时间有效时接受本步。控制器不重放旧动作，未改变原有 ROS 接入和保持流程。

[构建脚本](package.py)校验旧包及增量清单，复制旧包中登记的文件，使用原 URDF 资源，在新目录中修改运行接口并生成新的 `speed.sha256`。[离线环境](preflight.py)在 1 ms 物理步长上模拟 5 ms 控制、10 ms 编码器帧龄、手臂和夹爪分别 4 和 3 ms 的响应偏移。上述 8 组包含连续三件、两次重锁、目标消失和独立起姿。指令再由 Legion 实际桥接校验器配模拟发布端验证。单独的[回执测试](check_runtime.py)只用内存数据，增加错序、错误目标、重复时间、停止信号以及可选的实际计时。

5090 的验证副本保留在 `outputs/produce_hz200/r20-package-tODEFr`。在 5090 主检出内可复核清单和异常处理，以下命令不会连接设备。

```bash
sha256sum -c --quiet config/candidates/legion-hz200-r20-inputs-20261217.sha256
root=$PWD
cd outputs/produce_hz200/r20-package-tODEFr
sha256sum -c --quiet speed.sha256
export PYTHONPATH=.:$root/.venv-lift/sim-packages:/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$root/.venv-lift/bin/python" -B "$root/scripts/produce_hz200/check_runtime.py" --pace
```

[菜单更新脚本](install_menu.py)只用于从这次记录的 r19 原菜单进行一次切换，核对旧摘要、备份并在副本及切换后跑模拟菜单测试。旧菜单与测试需成对恢复，恢复前核对新版清单并检查有无其他改动。
