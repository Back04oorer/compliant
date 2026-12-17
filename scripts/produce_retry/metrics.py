"""Count an OPEN once per attempt, even when a fresh lock never arrives."""

import argparse
import json
from collections import Counter
from pathlib import Path


def fraction(n, total):
    return f"{n}/{total} ({100 * n / total:.1f}%)" if total else "—"


def line(summary):
    n = summary["retry_cases"]
    return (
        f"重抓 {n} 件  首次重抓夹起 {fraction(summary['first_retry_held'], n)}"
        f"  最终夹起 {fraction(summary['retry_held'], n)}"
        f"  抓抛完成 {fraction(summary['retry_ok'], n)}"
        f"  按每次重抓夹起 {fraction(summary['retry_attempt_held'], summary['retry_attempts'])}"
    )


def camera(rows):
    active = [r for r in rows if r.get("opens", 0) > 0]
    n = len(active)
    good = sum(bool(r.get("success")) for r in active)
    return {
        "n": len(rows),
        "ok": sum(bool(r.get("success")) for r in rows),
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "retry_cases": n,
        "retry_attempts": sum(r["opens"] for r in active),
        "relocked": sum(r["fresh_locks"] > 0 for r in active),
        "retry_ok": good,
        "retry_ok_rate": good / n if n else None,
        "retry_failures": dict(
            Counter(
                r.get("reason") or r["status"] for r in active if not r.get("success")
            )
        ),
    }


def camera_report(paths):
    out = {}
    for path in paths:
        rows = json.loads(path.read_text())
        summary = camera(rows)
        summary["fruit"] = {
            name: camera([r for r in rows if r["fruit"] == name])
            for name in ("banana", "carrot", "lemon")
        }
        out[path.stem] = summary
        n = summary["retry_cases"]
        print(
            path.stem,
            "重新锁定",
            fraction(summary["relocked"], n),
            "重抓后完成",
            fraction(summary["retry_ok"], n),
            "整体",
            fraction(summary["ok"], summary["n"]),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = camera_report(args.paths)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
