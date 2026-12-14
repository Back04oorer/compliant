# 双机版本管理

工程根目录为 `~/Brian/compliant`。两机共用 [Back04oorer/compliant](https://github.com/Back04oorer/compliant) 的 `main`，每台机器都有自己的完整检出。新对话从 [项目交接](CONTEXT.md) 开始。

## 查看当前版本

```bash
cd ~/Brian/compliant
./scripts/version --fetch
```

该命令刷新远端引用，显示分支、提交、最近的基准标签、未提交修改和相对 `origin/main` 的领先与落后数，并核对本机文件。离线执行 `./scripts/version` 使用上次获取的远端信息。非零退出码表示需要查看差异、文件缺失或命令未完成。检查不会切换版本或启动硬件。

## 交接改动

1. 开始前查本机状态。落后时先看 `git diff --stat HEAD..origin/main`，确认工作区干净、没有受影响的运行任务，再在 `main` 上执行 `git merge --ff-only origin/main`。有本机改动先和负责的 Chat 核对，双方都有新提交时分支保留后再合并。
2. 修改后运行对应测试，按路径暂存。用 `git diff --cached` 检查变更及敏感内容，再提交。并行任务使用独立的 `codex/` 短期分支。阶段性结论写入交接文档。同步到 GitHub 后，另一台机器重复第 1 步。
3. 每次换模型时保留旧基准，在目标机核对权重、标定与配置的来源。更新对应的 [5090 清单](../config/baselines/5090.sha256) 或 [Legion 清单](../config/baselines/legion.sha256)，记录测试范围，给通过验证的提交加新标签。历史标签保持原指向。
4. 真机部署另记实际启动时的 `git rev-parse HEAD`、设备、权重与配置校验值和验证结果。切换到已知基准前先检查本机状态，在独立检出中核对代码和标签当时的清单。运行中的程序可能仍在使用旧代码。

## Legion 实验版本

`brian-legion-next-angle-note-2026-12-14` 将 NEXT 额外的角度判断改为面板提示，保留 SDK 角度范围、主臂位置阻抗调整、从臂目标限制、反馈限幅和断流回退。升级后需重开右主臂进程和对比面板。

`brian-legion-next-half-2026-12-14` 将 B 改为平滑外力矩估计的 50%，旧档保留为 L。模型、配置清单和 A 档不变。新旧控制器与面板分开连接。已在 Legion 做隔离构建、模拟控制与真实 H5 离线回放，未实测 50% 档。

`brian-legion-next-ab-2026-12-14` 为右主臂力反馈对比版本。Legion 清单新增首版 MIT NEXT 的权重、归一化参数和模型配置。A 仍为默认。已在 Legion 隔离构建，验证原始录制回放与模拟控制，未重启实机或验证接触反馈。升级此包后，已运行的主臂下次启动才会加载新代码。见 [NEXT 操作记录](NERO_NEXT.md)。

## 双机基准

**当前标签 `brian-2026-12-14.1`** 在首次统一基准上收录 Legion 同日新增的 90 秒 NEXT 示范与关节活动范围统计。示范视频更新为本机的 `docs/NERO-NEXT-wide.mp4`，模型和控制代码保持不变。

| 项目 | 2026-12-14 · `brian-2026-12-14` |
|---|---|
| 5090 | 末端跟踪 `lift20_domain_03`、双倍范围 `ppo_vertical_gpu_05`、方块 Teacher 和 Student `d435_cube40_ik_01` |
| Legion | 真机入口引用的 Student 为 `open_first_followup`，另保留方块基准。NEXT 采集、训练、推理代码纳入同一仓库 |
| 版本范围 | 基于原 `main` 的 `326497a` 整合两机工作目录。保留仿真、看板与真实部署入口，标记代码和文件基准。未重新使能、运行或验收真机 |
| 标定工具 | `camera_calibration/` 由主仓库直接跟踪。Legion 原独立仓库的 `eff1fd6` 历史和工作区修改已单独备份 |

Git 跟踪源码、测试、说明、配置模板和校验清单。Python、CUDA、ROS 安装，`outputs/`、`runs/`、`data/`、`dual_arm_teleop/config/local.env`、`config/student_right_gripper.json` 和 NEXT 示例视频均在各机维护。首次检出需按本机实际接线填写 [配置模板](../dual_arm_teleop/config/local.env.example)，并准备目标机所需的本地文件。校验清单不能恢复缺失的文件。

## 离线验证入口

- 5090 在 `.venv-lift` 运行 `.venv-lift/bin/python -m pytest -q tests/test_fast_grasp.py tests/test_foundation_pose.py tests/test_piper_dashboard.py tests/test_timed_student.py`。
- Legion 在 ROS Jazzy 与 `dual_arm_teleop/install/local_setup.bash` 的环境下运行 `/usr/bin/python3 -m pytest -q dual_arm_teleop/tests`。Student 测试分为 ROS 模拟驱动和预览环境两组。NEXT 可运行 `./scripts/nero_next test`，使用合成数据。
- 两机都可用 `./tui --help` 和 `./.foundationpose/preview --help` 查看入口。实际控制、数据采集和设备重启需要单独安排。
