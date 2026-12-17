# 右臂 r21 部署记录

## Legion · 9 → 4 右从臂 r21 中段扩区 · 2026-12-17

新开 `tui` 的 9 → 4 显示“真机连续低弧线 r21 · 200 Hz · +Y 中段扩区”。9 → 2 不变。部署时标准档 follower 由旧 TUI 管理，退出原窗口会停止它。已打开的菜单可能仍载入 r20，需要在另一终端新开菜单，不要重复启动 follower 或并行控制。未启动相机，未使能或操控设备，未重启 follower。M 会移动机械臂，RUN 后稳定来料自动触发，只限隔离供料，空区也禁止进入。未做实机运动验证。

采用原区加 X [−48, −36]、Y (13.5, 18.5] cm 的中段，保留 55 cm 半径、−Y 抓取中心限制、200 Hz 反馈控制、原重试和全部运动限值。首抓、重锁和青框使用同一范围。未采用训练外框 30 × 40 cm。新增区旧盘几何复核未见相交，真机盘位仍待核对。仿真边线存在漏抓、再碰爪与柠檬开度超差。

新包 `~/Brian/produce-speed-real-20261217-r21-xbudsv`。在包内仅做离线检查用 `BRIAN_SPEED_PIN=dd8b6420987602a8448149880dda1725890d831b3988786fe15ad18b21ab627f ./scripts/student_right offline`。保留 r20 目录，旧菜单和测试备份在 `~/Brian/.backups/tui-produce-r21-ne5cxtbm`。Legion 菜单清单 `config/candidates/legion-reach-r21-tui-20261217.sha256`。Legion 11 组共 5,384 条模拟 MIT 指令及保持回执通过，两次模拟菜单测试各 7 项通过。单件 332 条内存计时平均 199.55 Hz，间隔 P95 5.64 ms，未包括现场视觉、ROS 或 CAN 往返。双机 Git 同步暂停。

## 复核

5090 的主检出为 `b99fb2fc70b2`，Legion 为 `badf0c571c07`，保留两边现有未提交改动。校验通过的 r20 副本与[增量清单](../../config/candidates/legion-reach-r21-inputs-20261217.sha256)由[构建脚本](package.py)生成单独的 r21 包。两机 speed.sha256 的 SHA-256 一致。原始实验文件 candidate.json 记录离线选版，其 offline_only 标记描述该实验。部署入口由新的封装和菜单单独提供，未修改原实验结果。权重 SHA-256 为 `6585be19c78721882d90925fa503b5cde1c03ddcdb20e97381690f2988c723b1`。桥接日志 variant 为 `produce_reach_r21`，沿用 r20 的时序和反馈字段。

5090 的 [22 项测试](../../outputs/produce_reach21/r21-package-VIy4Ys/tests.log)通过，含 1,578 组腕姿和抓取偏移与仿真逐项一致。两机都使用内存发布器复核错序、错误目标、过期回执和停止请求转入保持。[11 组自检](../../outputs/produce_reach21/r21-package-VIy4Ys/offline.log)包含原 8 组和新增区域中点三种水果。单次能完成自检不能证明所有朝向的真机成功率。实测需关注夹爪开度、J6 余量、跟踪抖动及空区重锁。

[菜单更新脚本](install_menu.py)只用于从本次核对的 r20 菜单切换一次。回退时先核对 r21 菜单清单，确认没有后续修改并恢复原来的 tui 和 tests/test_produce_tui.py，保留两个独立包。
