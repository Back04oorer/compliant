# r24 独立部署记录

## Legion · 右从臂 TUI 9 → 4 已切换 r24 · 2026-12-17

Legion 上新开的 `tui` 显示「真机连续低弧线 r24 · 200 Hz · PPO 高位回收」。9 → 2 仍为原只读预览。切换时已有旧 TUI 在管理 follower，退出旧窗口可能停止 follower。保留原窗口，另开终端进入新菜单，避免重复启动或并行控制。未启动相机或真机动作，未使能或重启 follower。M 会移动右臂，RUN 后自动连续抓抛并在空区等待补料，仅限隔离供料。现场高位回收净空、制动与离手再碰仍需实测。

包为 `~/Brian/produce-speed-real-20261217-r24-PyEyB5`，speed.sha256 的摘要为 `c3844fd5ed8a732650ab1308750e6be7f720a155805d55f02b48585b9695de24`。保留原 r21 目录及菜单备份 `~/Brian/.backups/tui-produce-r24-3a_uy9x4`。Legion 的校验清单为 `config/candidates/legion-center-r24-tui-20261217.sha256`。11 组 5,132 条模拟 MIT 指令与保持回执通过。错序、错误目标、过期回执、S 停止请求的内存模拟均通过。单件内存计时 199.73 Hz，间隔 P95 5.64 ms，不含相机、ROS 和 CAN 往返。切换前后模拟菜单测试各 7 项通过。双机自动同步暂停。

5090 本地基线 b99fb2fc70b2，Legion 本地基线 badf0c571c07。两机保留工作区原改动。新建独立目录，复用核过的 [r21 部署包](../produce_reach21/DEPLOY.md)，按 [增量输入清单](../../config/candidates/legion-center-r24-inputs-20261217.sha256) 加入 r23 下探和 r24 随挥网络。保留原始实验文件与离线标记，部署由新会话加载器和已校验入口提供。每次 begin 重置随挥状态。与训练相同，随挥策略在 DualRate 后、r20 反馈残差与最终驱动检查前运行。继续使用 r21 腕姿、区域、重试、限位和夹爪检查。未加入固定回位点或运动规划。日志 variant 为 `produce_center_r24`，带 r23 和 r24 摘要。仿真对比基准为 r23，上一次真机入口为 r21。

## 校验与回退

两机部署包清单摘要相同，5090 新建目录重建验证和 [35 项回归测试](../../outputs/produce_center24/r24-package-ndbpQ6/tests.log) 均通过。5090 [部署校验清单](../../config/candidates/5090-produce-center-r24-deploy-20261217.sha256) 和 [离线评估](README.md) 保留在本机。Legion 自检日志位于新包内的 offline.log 及 timing.log。只做设备外复核，可在 Legion 的新包目录内执行以下命令。

```bash
BRIAN_SPEED_PIN=c3844fd5ed8a732650ab1308750e6be7f720a155805d55f02b48585b9695de24 ./scripts/student_right offline
```

[切换脚本](install_menu.py) 仅供审计本次 r21 到 r24 的单次变更。回退前需检查没有后续更改，核对新菜单和旧包摘要，再还原备份中的 tui 和 tests/test_produce_tui.py。只更新磁盘文件，旧进程仍使用其启动时的代码。

| Legion 文件 | SHA-256 |
| --- | --- |
| tui | `9e3f8e04a43765aca5fed00181fd182bab01588a287edf231b57a6d60f3ad5e6` |
| tests/test_produce_tui.py | `e6c27b712c658bf4b1141a563e76394781ac988f0884e104cc014d60be0370b4` |
| offline.log | `37af1b732d391e6a4353a429d6d67be8af985c0bd49baa17eff69c1f47b707c6` |
| timing.log | `e6a6743a7fd26cd75e82274242f668b554824bcdbdcc7f430f6cf3ee864ca19f` |
