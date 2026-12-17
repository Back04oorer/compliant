# Brian · compliant

- 接续 NERO 或 compliant 时先读 [项目交接](docs/CONTEXT.md)，再看 [双机版本管理](docs/VERSIONS.md)。注明日期的实验是历史背景。最新进展以实际代码、实验记录和目标机器为准。
- 开工先查 `git status -sb` 和 `./scripts/version --fetch`。离线可省略 `--fetch`，说明远端尚未验证。只读咨询不改工作区。
- GitHub 默认分支 `main` 是 5090 主线，`legion` 保留 Legion 独立历史。双机自动同步仍暂停。暂停时只查本地版本，不自动拉取、合并、提交或推送。用户明确要求发布时核对目标分支和文件范围，保留两边改动，不强推。
- 5090 直接接相机、USB-CAN 和 NERO，是真机、遥操作、NEXT 和仿真训练的默认主机。部署先核对 [5090 运行包](scripts/host5090/README.md)、`~/Brian/nero-5090/current`、校验清单和设备状态。Legion 保留原现场。请区分代码同步、离线验证和实机验收。
- 完成独立改动后跑对应测试，检查暂存差异，只提交本任务的文件。阶段性进展更新交接文档，按用户授权同步 GitHub。部署基准改变时一并更新校验清单、记录和版本标签。
