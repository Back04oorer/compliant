"""Summarize completed J sessions without a ROS node or device."""
import json
from pathlib import Path


def rows(folder):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/right/student/trial":
            yield json.loads(deserialize_message(data, String).data)


def trials(events):
    """Count each run (G) once between returns. Pauses and N steps do not split a run."""
    current = None
    for event in events:
        kind = event["event"]
        if kind == "topcam" and (event["policy"] != "timing_10_v7_aug05c3"
                or event.get("student_sha256") != "140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962"):
            raise ValueError("非 J 时序版记录")
        if kind == "return_finished" and event["arrived"]:
            if current:
                yield current
                current = None
        if kind == "mit_started":
            if not current:
                current = dict(run=False, steps=0, active=0, passed=False, stop="无验收记录")
            current["run"] |= event.get("phase") == "run"
        if not current:
            continue
        if kind == "target_accepted":
            current["steps"] += 1
            current["active"] += int(event["compliance"]["yielding"])
        elif kind == "observation" and event.get("status") == "Measured lift >=200 mm for 1 s":
            current["passed"] = True
        elif kind in ("mit_confirmed", "fault", "hold_unconfirmed"):
            current["stop"] = event["reason"]
    if current:
        yield current


def show(root):
    paths = sorted(root.glob("*/metadata.yaml"))
    if not paths:
        print("J 尚无已关闭的抓取记录。完成试验后按 Q 关闭抓取窗口再查看。")
        return
    for path in paths[-5:]:
        items = list(trials(rows(path.parent)))
        runs = [r for r in items if r["run"]]
        passed = sum(r["passed"] for r in runs)
        rate = f"{passed}/{len(runs)}（{passed/len(runs):.1%}）" if runs else "暂无 G 轮次"
        print(f"{path.parent.name}  连续抓取通过 {rate}  仅分步 {len(items)-len(runs)} 轮")
        if path == paths[-1]:
            for i,r in enumerate(items, 1):
                mode = "G" if r["run"] else "N"
                result = "通过" if r["passed"] else "未验收 · "+r["stop"]
                print(f"  {i:2}  {mode}  {r['steps']} 步  让位 {r['active']} 步  {result}")
    print("最近 5 个已关闭会话。以回位完成分轮，同轮暂停续跑只算一次。")
    print("G 启动后中断也计入分母，纯 N 单列。通过条件为视觉确认抬升至少 200 mm 并稳定 1 s。")


if __name__ == "__main__":
    show(Path(__file__).resolve().parents[1]/"runs/student_topcam")
