"""Publish deterministic live and final checkpoints on fixed baseline layouts."""
import argparse
import json
from pathlib import Path
from time import sleep,time

from .drift_eval import evaluate
from .gpu_policy import load_actor
from .model import SCENES


def watch(run,baseline):
    layouts = json.loads(baseline.read_text())
    cases = [dict(r,box_xy_yaw=r["layout"]) if "layout" in r else r for r in layouts]
    stamp = None
    while True:
        final = (run/'policy.pt').exists()
        ckpt = run/('policy.pt' if final else 'latest.pt')
        state_path = run/'progress.json'
        if not ckpt.exists() or not state_path.exists():
            sleep(1)
            continue
        state = json.loads(state_path.read_text())
        if state['phase'] == 'failed':
            return
        if final and state['phase'] not in ('final_eval','complete'):
            sleep(.5)
            continue
        current = (ckpt.name,ckpt.stat().st_mtime_ns)
        if current == stamp:
            sleep(1)
            continue
        # Snapshot atomically replaced weights for the full evaluation.
        contents = ckpt.read_bytes()
        stable = run/'eval_policy.pt'
        stable.write_bytes(contents)
        steps = load_actor(stable).num_timesteps
        output = run/('after_deterministic.json' if final else 'live_deterministic.json')
        cfg = json.loads((run/'config.json').read_text())
        evaluate(stable,cases,output,SCENES[cfg.get('scene','original')],cfg.get('frozen_tracker'))
        stable.unlink()
        episodes = json.loads(output.read_text())
        if final:
            baseline_path = run/'baseline.json' if (run/'baseline.json').is_file() else run/'baseline32.json'
            baseline_rows = layouts if all('layout' in r for r in layouts) else json.loads(baseline_path.read_text())
            assert [(r['seed'],r['layout']) for r in baseline_rows] == [(r['seed'],r['layout']) for r in episodes]
            tmp = state_path.with_suffix('.eval.tmp')
            tmp.write_text(json.dumps(dict(state,phase='complete',updated=time())))
            tmp.replace(state_path)
            return
        dest = run/'checkpoint_eval.json'
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(steps=steps,episodes=episodes)))
        tmp.replace(dest)
        stamp = current


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('baseline',type=Path)
    a = p.parse_args()
    watch(a.run,a.baseline)
