# NERO Pose 抓取训练看板

从仓库根目录启动服务：

```bash
python3 -m sim.piper_compliance.dashboard --host 127.0.0.1 --port 8765
```

打开 [本机看板](http://127.0.0.1:8765/fast-grasp/)，在「训练谱系」里展开续训分支，点击节点切换正在跑的训练和历史训练。展开「配置与 checkpoint 来源」查看本次配置和来源权重。训练时添加 `--live` 可开启实时采样画面。训练和输出目录见 [快速抓取说明](../piper_fast_grasp/README.md)。
