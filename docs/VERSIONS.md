# 双机版本管理

2026-12-17 起默认在 5090 本地部署。见 [主机说明](../scripts/host5090/README.md) 和 [r24 运行清单](../config/candidates/5090-host-r24-20261217.sha256)。双机同步暂停期间保持分叉，在本机运行 `./scripts/version`。下文的发布流程和历史标签不代表当前加载的运行包。

工程根目录为 `~/Brian/compliant`。在 [Back04oorer/compliant](https://github.com/Back04oorer/compliant) 中，**5090 使用默认分支 `main`**，Legion 独立保留在 [legion](https://github.com/Back04oorer/compliant/tree/legion)。两边均保留各自的提交历史。2026-12-17 的部署包源码可按各自分支中的 [SOURCES.tsv](../deployments/20261217/SOURCES.tsv) 定位。新对话从 [项目交接](CONTEXT.md) 开始。

## 查看当前版本

```bash
cd ~/Brian/compliant
./scripts/version
git status -sb
```

暂停期间使用本机缓存。版本脚本始终比较 `origin/main`，在 Legion 上应以 `git status -sb` 显示的 `origin/legion` 跟踪关系为准。检查不会切换版本或启动硬件。

## 交接改动

1. 开始前查本机状态，核对当前分支与运行任务。默认在 5090 的 `main` 开发。保留 Legion 的独立检出，避免把两边的历史差异当成待同步的提交。
2. 修改后运行对应测试，按路径审查变更及敏感内容。双机自动同步暂停期间仅按明确授权发布。并行任务使用独立的 `codex/` 短期分支。阶段性结论写入交接文档。
3. 每次换模型时保留旧基准，在目标机核对权重、标定与配置的来源。更新对应的 [5090 清单](../config/baselines/5090.sha256) 或 [Legion 清单](../config/baselines/legion.sha256)，记录测试范围，给通过验证的提交加新标签。历史标签保持原指向。
4. 真机部署另记实际启动时的 `git rev-parse HEAD`、设备、权重与配置校验值和验证结果。切换到已知基准前先检查本机状态，在独立检出中核对代码和标签当时的清单。运行中的程序可能仍在使用旧代码。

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
