"""Publish a paired, layout-matched comparison of frozen-controller upper PPO runs."""
import argparse
import csv
import hashlib
import json
from html import escape
from pathlib import Path
from string import Template

import numpy as np

from .run_record import write_json

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT/'sim/piper_compliance/web/upper-comparison.html'


def read(path):
    return json.loads(path.read_text())


def outcome(run, filename, layouts):
    rows = read(run/filename)
    actual = [(row['seed'], row['layout']) for row in rows]
    expected = [(row['seed'], row['box_xy_yaw']) for row in layouts]
    if actual != expected or any(type(row['success']) is not bool for row in rows):
        raise ValueError(f'Mismatched paired evaluation in {run/filename}')
    return np.array([row['success'] for row in rows], dtype=int)


def success_text(values):
    return f'{values.sum()}/{len(values)}（{100*values.mean():.1f}%）'


def publish(directory, final):
    protocol = read(directory/'protocol.json')
    layouts = read(directory/'layouts.json')
    for path, key in [(directory/'layouts.json','layout_sha256'),
                      (ROOT/protocol['parent'],'parent_sha256'),
                      (ROOT/protocol['frozen_tracker'],'tracker_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError(f'Experiment input changed: {path}')
    if len({tuple(row['box_xy_yaw']) for row in layouts}) != len(layouts):
        raise ValueError('Duplicate evaluation layouts')
    runs = {key:ROOT/'outputs/lift20'/name for key,name in protocol['arms'].items()}
    configs = {key:read(run/'config.json') for key,run in runs.items()}
    for field in ('learning_rate','gamma','gae_lambda','batch_size','n_epochs','use_sde',
                  'sde_sample_freq','reward','scene','initial_timesteps'):
        if configs['ik'][field] != configs['rl'][field]:
            raise ValueError(f'Unequal upper-policy training settings: {field}')
    initial = {key:outcome(run,'baseline.json',layouts) for key,run in runs.items()}
    rows = []
    after = {}
    for key,run in runs.items():
        cfg = configs[key]
        tracker = cfg.get('frozen_tracker')
        expected_tracker = str((ROOT/protocol['frozen_tracker']).resolve()) if key=='rl' else None
        if tracker != expected_tracker or (ROOT/cfg['resume']).resolve() != (ROOT/protocol['parent']).resolve():
            raise ValueError(f'Unexpected controller or upper policy in {run}')
        for name,expected in [('seed',protocol['training_seed']),('layout_scale',protocol['layout_scale']),
                              ('n_envs',protocol['n_envs']),('n_steps',protocol['n_steps']),
                              ('steps',protocol['steps_per_group']),('resumed_optimizer',True),
                              ('eval_seeds',[row['seed'] for row in layouts])]:
            if cfg[name] != expected:
                raise ValueError(f'Mismatched {name} in {run}')
        final_text = change = '待评估'
        if final:
            if read(run/'timing.json')['steps'] != protocol['steps_per_group']:
                raise ValueError(f'Incomplete training in {run}')
            after[key] = outcome(run,'after_deterministic.json',layouts)
            final_text = success_text(after[key])
            diff = 100*(after[key]-initial[key]).mean()
            change = f'{diff:+.1f} 个百分点'
        label = '原 IK' if key=='ik' else '冻结 lift20_domain_03'
        rows.append(f'<tr><th scope="row"><a href="/fast-grasp/?run=lift20%2F{escape(run.name)}">{label}</a></th>'
                    f'<td>{success_text(initial[key])}</td><td>{final_text}</td><td>{change}</td></tr>')
    prior_gap = 100*(initial['ik']-initial['rl']).mean()
    findings = f'<p>微调前，IK 组领先 {prior_gap:.1f} 个百分点。两组正在使用相同预算微调。</p>'
    if final:
        ik, rl = after['ik'], after['rl']
        delta = (initial['ik']-initial['rl']) - (ik-rl)
        # Preserve all four outcomes for each layout in each bootstrap resample.
        rng = np.random.default_rng(170012)
        resampled = rng.choice(delta, size=(20000,len(delta))).mean(axis=1)*100
        lo,hi = np.percentile(resampled,[2.5,97.5])
        after_gap = 100*(ik-rl).mean()
        both = int((ik & rl).sum())
        ik_only = int(((ik==1)&(rl==0)).sum())
        rl_only = int(((ik==0)&(rl==1)).sum())
        neither = len(ik)-both-ik_only-rl_only
        findings = (f'<p>IK 成功率减去 RL 成功率，微调前为 {prior_gap:.1f} 个百分点，微调后为 '
                    f'{after_gap:.1f} 个百分点。差距缩小量为 {100*delta.mean():+.1f} 个百分点'
                    f'（按摆位配对自助抽样的 95% 区间为 {lo:.1f} 至 {hi:.1f}）。</p>'
                    f'<p>微调后两组均成功 {both} 次，仅 IK 成功 {ik_only} 次，仅 RL 成功 {rl_only} 次，'
                    f'两组均失败 {neither} 次。仅用一个训练种子，区间反映摆位抽样的不确定性。</p>'
                    '<p><a href="cases.csv" download>下载逐摆位结果 CSV</a></p>')
        payload = dict(layouts=len(ik), steps_per_group=protocol['steps_per_group'],
                       before={k:int(v.sum()) for k,v in initial.items()},
                       after={k:int(v.sum()) for k,v in after.items()},
                       both=both,ik_only=ik_only,rl_only=rl_only,neither=neither,
                       gap_reduction_pp=float(100*delta.mean()),paired_ci95_pp=[float(lo),float(hi)])
        write_json(directory/'results.json',payload)
        tmp = directory/'cases.csv.tmp'
        with tmp.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['seed','x_m','y_m','yaw_rad','ik_before','rl_before','ik_after','rl_after'])
            for i,row in enumerate(layouts):
                writer.writerow([row['seed'],*row['box_xy_yaw'],initial['ik'][i],initial['rl'][i],ik[i],rl[i]])
        tmp.replace(directory/'cases.csv')
    page = Template(TEMPLATE.read_text()).substitute(rows='\n'.join(rows), findings=findings,
             count=len(layouts), budget=f"{protocol['steps_per_group']:,}", updates=protocol['updates'])
    tmp = directory/'report.tmp'
    tmp.write_text(page)
    tmp.replace(directory/'report.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    publish(args.directory,args.final)
