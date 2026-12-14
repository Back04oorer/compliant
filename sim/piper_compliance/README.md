# NERO Pose 抓取训练看板

打开 [NERO 训练看板](https://zeno-5090-033.tail7dc424.ts.net/)，用账号 `nero` 和现有看板密码登录。看板保留 40 mm 方块、末端轨迹跟踪、双倍摆位范围 PPO 三项基准，可查看方块 Student 和 30 组 IK/RL 轨迹回放。

双倍范围 PPO 的逐回合日志已清理。缺少 `monitor.csv` 时，看板读取同目录的 `monitor_summary.json`，其中保留总回合数、最近 100 回合和按原看板规则抽样的曲线。

训练机由 `nero-dashboard-share.service` 维护这一个看板。Tailscale Funnel 将 HTTPS 请求转发到回环地址的 `18768` 端口。训练记录与视频直接读取仓库的 `outputs/`。发布范围见 [训练记录清单](../../config/nero-dashboard-runs.txt)。今后要在此网址展示新实验，将对应的 `组名/实验名` 加入清单后执行 `systemctl --user restart nero-dashboard-share.service`。登录密码保存在服务的私有配置目录。

展开「配置与 checkpoint 来源」查看训练配置和来源权重。训练时添加 `--live` 可开启实时采样画面。训练和输出目录见 [快速抓取说明](../piper_fast_grasp/README.md)。
