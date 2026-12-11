# 检查已有 PiPER rosbag 轨迹

在 PiPER 数据容器中运行 `python3 scripts/project_tui.py --execute`，按 `b` 选择已完成的 bag。菜单使用 `--mode check` 导出并校验原始关节顺序、时间和回放目标。NERO 使用七个臂关节和独立夹爪。

## 检查结果

`request.json` 保存检查参数，`preflight.json` 列出关节参考范围越界情况和轨迹时长。
`recorded_trajectory.json` 保存原始序列，`replay_targets.json` 保存重采样目标。
菜单使用的 `recording` 规则还会写出 `recording_plan.json`，包含轨迹和快照参数。
