# 塑料柠檬 · MuJoCo

解压后将 `scene.xml` 与同目录的文件一起保留。在 MuJoCo 打开 `scene.xml` 可查看桌面上的自由刚体，固定相机有 `detail` 和 `top`。单独复用物体时可引用 `lemon.xml`，外部场景需要正确设置相对资源路径，桌面须与物体碰撞掩码匹配。内置场景的桌面高度为 0 m。

- `lemon.obj`、`lemon.mtl` 和 `peel.png` 是以米为单位的带 UV 外观模型，原点位于包围盒中心，尖端朝 −X。凹点、合模线和黄色纹理按照片效果程序生成。
- `contact.obj` 是平滑轮廓的简化凸包，尖端内凹处会被填平。`lemon_contact` 负责质量、惯量和接触，`lemon_visual` 仅用于显示。
- `lemon.xml` 默认质量 **20 g**，惯量按均匀实心凸包估算。空心情况未知。物体的滑动、扭转、滚动摩擦参数为 0.65、0.001 m、0.00025 m。实际接触还取决于另一侧的参数。这些均为仿真假设。

## 尺度依据

按 [MCHOSE A7 V3 Pro 规格](https://www.mchose.store/products/mchose-a7-v3-series-lightweight-wireless-gaming-mouse)的 125.8 × 63.2 mm 平面尺寸换算。IMG_5604 中鼠标最小外接矩形约 1700 × 926 px，柠檬约 1229 × 848 px。按鼠标长边得到 90.9 × 62.8 mm，按短边得到 83.9 × 57.9 mm。两者受镜头透视、轮廓高度及鼠标侧键影响。取近似值 **88 × 61 mm**，假设截面接近圆形，厚度取 **60 mm**。这两种换算结果不能视作误差界限。

`build.py` 保存了按照片轮廓采样、平滑过的直径比例，重建无需原照片。重新生成会覆盖本目录的 OBJ、MTL、纹理和物体 XML。只改质量可直接编辑 `lemon.xml` 中的 `mass`（kg）。重建需要 NumPy、SciPy 和 OpenCV，在模型目录执行以下命令可恢复默认值。

```bash
python build.py --size-mm 88 61 60 --mass-g 20
```

## NERO 项目内验证

在 5090 图形桌面的仓库根目录运行以下命令打开 MuJoCo。按 1 查看抓取区，2 跟随柠檬，3 查看全景，4 切到标定顶视相机。左键拖动旋转自由视角，滚轮缩放。空格播放或暂停预先计算的仿真，R 回到起始帧。关闭窗口即退出。

```bash
XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 MUJOCO_GL=glfw .venv-lift/bin/python -m sim.piper_fast_grasp.lemon_demo --view
```

在 compliant 仓库根目录执行。无渲染时只需 MuJoCo 和 NumPy，录制 MP4 需要 EGL 和 FFmpeg。

```bash
.venv-lift/bin/python -m sim.piper_fast_grasp.lemon_demo
MUJOCO_GL=egl .venv-lift/bin/python -m sim.piper_fast_grasp.lemon_demo --video outputs/plastic_lemon/nero.mp4
.venv-lift/bin/python -m pytest -q tests/test_plastic_lemon.py tests/test_fast_grasp.py
```

演示沿用 2026-12-14 右臂、桌面及相机模型，使用椭圆摩擦锥，物体初始 XY 为 (−0.410, 0) m。脚本根据静置后的仿真真值规划固定方向的抓取，逆解只用于生成控制目标，物体自由运动。末秒以 100 Hz 检查带载接触、相对初始高度以及物体中心在夹爪坐标系中相对该秒首样本的位移。修改尺寸后，演示的固定开度和轨迹也可能需要调整。没有接入方块 PPO、FoundationPose 或硬件。
