# PiPER 离线推理容器

```bash
docker build -f docker/Dockerfile.ros1-data -t piper-ros-noetic:local .
docker build -f docker/Dockerfile.inference -t piper-inference .
```

历史数据和检查点以只读方式挂载。模型输入和预测命令见[离线检查](07_rgb_act_predictions.md)。
