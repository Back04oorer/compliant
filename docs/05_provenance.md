# 来源、许可与验证范围

Top 双目鱼眼标定入口调用外部仓库
`https://github.com/Back04oorer/fisheye_calibration`，固定 commit
`6ea4206ab2b1279171ee04a27990178b9992db57`。
源码保存在 Git 忽略的 `external/` 中，通过 `scripts/setup_calibration.sh` 获取；
本仓库提供 TUI 入口和原生 MJPEG 相机适配，复用上游标定、验证及导出流程。
`patches/fisheye-bottom-ab.patch` 保存 Bottom A/B 采集及验证目标、提示圈和回归测试的局部修改，
由安装脚本应用到上述固定版本；完整上游源码仍从外部仓库获取。
该版本未发现独立 LICENSE 文件，不将外部源码归入本仓库许可。
使用范围见[相机标定指南](06_camera_calibration.md)。

NERO 模型来自 AgileX [agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de)。仓库包含展开的 `nero_with_gripper_description.xacro`、其关节与惯量、对应的显示和碰撞网格以及 MIT 许可证。URDF 中的 `package://agx_arm_description/` 对应 `sim/assets/agx_arm_description/`。

离线 PiPER 模型与消息位于 `src/piper_ros`，保留其原许可证。`training` 来自 Stereo-patch 提交 `26290bcd247f1fb373a517a7057f66fd40ef1198`，保留 Apache-2.0 LICENSE/NOTICE。源文件校验使用 `python3 scripts/source_manifest.py --check`。
