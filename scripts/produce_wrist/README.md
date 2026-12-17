# r11 旋转抓取与随机补料

2026-12-16 选用 `outputs/produce_wrist/margin.npz`，对应角落强化第 32 轮，包含首轮腕姿策略和新增的连续修正权重。需要已有的 r10 低层动作及试提控制器。独立连续投放复测见 [26 件回放](../../outputs/produce_wrist/r11_continuous.mp4)。[汇总结果](../../outputs/produce_wrist/r11_report.json) 和 [固定点分布图](../../outputs/produce_wrist/coverage.png) 仅适用于仿真。

在 5090 本机执行。仅用于 MuJoCo 和合成 RGB-D，不含设备控制入口。沿用 r10 夹持、重抓、试提、100 Hz 七轴与夹爪控制、关节预算。角度动作由 PPO 学习。输入是类别、位置、朝向及相对各候选夹持方向的观测。动作是 41 个绝对偏航选项的分布以及三维抓点修正。物体角度不会直接赋给新的腕姿动作。全程没有新增 IK 或路径规划器。

`policy.py` 实现推理。边界实验另训练连续残差，修正偏航、接近位置和抓点。回报包含是否夹起、实际飞行、对齐、关节速度、加速度、冲击、做功及动作时间。对碰撞、关节预算异常、离手后碰爪等扣分。物理接触和物体实际运动用于评分。单次闭环动作使用已有的编码器速度估计、夹爪反馈与稳定的视觉锁定。新一轮试抓仍需重新观察。

## 复现

依赖已有的本地 r10 模型、仿真资源、测量起始状态、相机标定和 FoundationPose 权重。工作目录为 compliant。运行会更新同名实验结果，复跑前请另存待比较文件。第一阶段做 3,072 次探索，以探索回报拟合的模型预训练 PPO，再做 65 × 96 次物理微调。后两个残差实验均独立从第一阶段出发，分别训练 96 × 96 和 64 × 96 次，主评估指标包含失败扣分。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
wrist_sim() {
    local module="$1"
    shift
    PYTHONPATH=.:.venv-lift/sim-packages:/usr/lib/python3/dist-packages .venv-lift/bin/python -m "scripts.produce_wrist.$module" "$@"
}
wrist_sim rollout
wrist_sim train
wrist_sim fine
wrist_sim fine --margin
wrist_sim grid
wrist_sim grid --checkpoint fine.npz
wrist_sim grid --checkpoint margin.npz
```

固定测点使用已知的加噪位姿和随机化物理参数，不需要相机。右臂基座坐标 X、Y 各五档，覆盖中心、四边和角落，24 个朝向，每次一件。每个测点共 72 次。网格结果用于找薄弱位置，后两种残差的训练分布参考了这里的弱项。

连续投料沿用 [r10 测试方法](../produce_probe/REFILL.md) 的 free 模式，区域按道具中心计。道具初始高度约 11.5 至 19.5 cm，投向 30 × 30 cm，实际触桌后仍可能滚动出界。离线进程内将轮廓贴边作为视觉信息，中心和估计必须有效，三帧稳定才可锁定。额外 2D 候选仍可能阻止锁定。每件等待最多 2 秒，超时后仿真移走，执行中断则下一件切换场景。空区后由脚本在新锁定上模拟 G。真机 TUI 和启动流程保持原样。

```bash
wrist_video_eval() {
    .foundationpose/run python -m scripts.produce_wrist.evaluate --record "$@"
}
wrist_video_eval --ablation --tag control
wrist_video_eval --ablation --tag control2 --seed 217860 --count 90
wrist_eval_set() {
    wrist_video_eval --checkpoint "$1" --tag "$2"
    wrist_video_eval --checkpoint "$1" --tag "$3" --seed 217860 --count 90
    wrist_video_eval --checkpoint "$1" --tag "$4" --seed 914367 --count 90
}
wrist_eval_set selected.npz first second check
wrist_eval_set fine.npz final final2 blind
wrist_eval_set margin.npz edge edge2 edgecheck
wrist_sim report
```

标签是本地实验文件前缀。control 与 control2 是仅放宽 r10 朝向和轮廓时的对照。first 与 second 是首轮腕姿 PPO。final 与 final2 是首次边缘修正候选，实际取舍以交接记录为准。edge 与 edge2 是角落强化候选。check、blind、edgecheck 是同一批独立的 90 次新投放。相同种子的初始位姿、速度、道具、等待时间一致。前次抛完姿态、视觉估计与滚动落点可能有差异。成功要求双指持物抬升至少 7 cm、完成挥动且离手后沿 −Y 飞过 20 cm。扩展平桌没有接料盘碰撞。另计 55 至 75 cm 的数量。

回放重绘记录的完整关节、夹爪、道具状态，每段限一个场景，检查原始时间戳连续后以 25 fps 输出。右图为合成顶视图，文字来自延迟视觉、策略和正向运动学。下列区间为本次首轮记录，复跑后需重新核对。

```bash
.foundationpose/run python -m scripts.produce_wrist.movie first 2 28 continuous "首轮训练   /   连续 27 件"
.foundationpose/run python -m scripts.produce_wrist.movie first 23 29 sample "全区随机投放   /   首轮训练"
.foundationpose/run python -m scripts.produce_wrist.movie edge 23 29 r11_demo "全区随手丢   /   含一次失败"
.foundationpose/run python -m scripts.produce_wrist.movie edge 2 8 r11_border "靠边取物   /   连续 7 件"
.foundationpose/run python -m scripts.produce_wrist.movie edgecheck 29 54 r11_continuous "新样本复测   /   连续 26 件"
wrist_sim coverage margin
```
