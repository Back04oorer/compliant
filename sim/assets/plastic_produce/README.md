# 道具香蕉与胡萝卜

用 MuJoCo 打开 `scene.xml` 即可查看两件自由刚体。可切换 `top` 俯视和 `detail` 斜视。单独加载 `banana.xml` 或 `carrot.xml` 只定义物体，需由外部场景提供桌面。把同名的 OBJ、MTL、PNG 与 XML 放在一起。OBJ 单位为米，局部 X 正方向朝柄或叶，Z 轴朝上，原点在夹取区域附近。碰撞凸包顶点直接写在各自 XML 中。

## 视频与尺度

依据 IMG_5634.MOV 约 2.7 s 的轮廓，结合开头的鼠标和柠檬以及约 5.5 s 的侧视画面。视频按 900 × 1600 解码量取。参考柠檬约 322 × 223 px 和已有的 88 × 61 mm 估算，局部比例约 3.65 px/mm。胡萝卜在不同视角下的投影有变化，按约 3.5 px/mm 估计。相机没有标定，厚度和不可见一侧按近似截面补齐。

| 物体 | 估算尺寸 | 接触模型 |
| --- | --- | --- |
| 香蕉 | 局部包围盒约 206 × 97 × 42 mm，97 mm 包含内弯，夹取处厚约 41 mm | 沿弯曲中线划分 7 个凸包 |
| 胡萝卜 | 橙色根部约 164 mm，含叶总长约 229 mm，最大宽度约 45 mm | 根部 3 个凸包，4 片绿叶仅供显示 |

纹理、合模线和叶片由程序近似。两者质量各暂取 20 g，按分段凸包体积分配。内腔和摩擦未测量，叶片随根部刚性运动。柔性形变和叶片碰撞未建模。两件道具均使用 `contype=4`、`conaffinity=13`，可与彼此、原有柠檬、桌面和夹爪接触。

如需修改，安装 NumPy、SciPy 和 OpenCV，在该目录运行以下命令。尺度是相对当前重建的等比倍数。命令会重写两件物体的 XML 和视觉资源，改尺寸后还需复核摆放及夹爪开度。

```bash
python build.py --banana-g 20 --carrot-g 20 --banana-scale 1 --carrot-scale 1
```

## NERO 三件道具演示

以下命令在 compliant 仓库根目录执行。带机械臂的演示依赖项目中的 URDF、柠檬和相机标定场景。便携包包含独立两件道具场景与 NERO 回放。

```bash
XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 MUJOCO_GL=glfw .venv-lift/bin/python -m sim.piper_fast_grasp.produce_demo --view
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_demo --target banana
.venv-lift/bin/python -m sim.piper_fast_grasp.produce_demo --target carrot
.venv-lift/bin/python -m pytest -q tests/test_plastic_produce.py tests/test_plastic_lemon.py tests/test_fast_grasp.py
```

按 B 或 C 切换香蕉和胡萝卜，空格播放或暂停，R 回到起点。1 查看桌面，2 跟随所选道具，3 全景，4 标定顶视相机。可在命令中使用 `--video outputs/plastic_produce/banana.mp4` 代替 `--view` 录制，需 FFmpeg 和可用渲染后端。

固定摆位的两次演示分别从相同初始场景开始。使用仿真真值和手工选择的夹点、开度及逆运动学，物体靠接触力抬升。末秒以 100 Hz 采样夹爪坐标系中物体原点相对该秒首样本的位移。未进行随机摆位成功率评估、视觉跟踪、PPO 训练或实机验证。
