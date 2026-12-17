"""Fit the original FoundationPose Student on latency-randomized episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from . import mit_fp_distill as fp
from .latency_ppo import (BASE, ROOT, SOURCE, NOMINAL, SLOW, digest, gaussian, init,
                          load, metrics, p, parameters, roll, sample)


def collect(job):
    row, path, oracle, profile = job
    p.env.profile, p.env.fp = profile, None
    _, pairs = fp.rollout(p.env,row,load(path),oracle,True)
    return pairs


def validate(pool, rows, path):
    weights = parameters(gaussian(path))
    jobs = [(r['seed'],weights,np.zeros(5,dtype='f'),profile,r['estimate'],1.,365)
            for r in rows if 'estimate' in r
            for profile in (NOMINAL,SLOW,sample(r['seed']),(14,140.,2,160.,90))]
    results = list(pool.map(roll,jobs,chunksize=1))
    report = {name:metrics(results[j::4]) for j,name in enumerate(('nominal','slow','mixed','140ms'))}
    report.update(registered=len(jobs)//4,total=len(rows),sha256=digest(path))
    print(path,*[r['pass'] for r in report.values() if isinstance(r,dict)],flush=True)
    return report


def distill(args):
    out = ROOT/args.run
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(1509)
    train,val = (fp.cases(SOURCE/'poses',part,centered=True) for part in ('train','validation'))
    teacher,student = load(args.teacher).requires_grad_(False),load(args.teacher).train()
    examples = []
    report = dict(teacher=str(args.teacher),epochs=args.epochs,samples=[],scores={})
    # The offline CPU sandbox disallows the local socket used by forkserver.
    context = mp.get_context('fork' if args.device == 'cpu' else 'forkserver')
    with ProcessPoolExecutor(args.workers,mp_context=context,initializer=init) as pool:
        teacher,student = teacher.to(args.device),student.to(args.device)
        path = args.teacher
        for i,stage in enumerate(('teacher','dagger')):
            jobs = [(r,path,i==0,sample(r['seed']+i*2000)) for r in train]
            blocks = list(pool.map(collect,jobs,chunksize=1))
            examples.append(torch.from_numpy(np.concatenate([b for b in blocks if b is not None])))
            report['samples'].append(len(examples[-1]))
            x,y = fp.labels(teacher,torch.cat(examples).to(args.device))
            fp.fit(student,(x,y),args.epochs)
            path = out/f'{stage}_student.pt'
            payload = torch.load(args.teacher,map_location='cpu',weights_only=True)
            payload.update(algorithm='FoundationPose distillation',teacher_sha256=digest(args.teacher),
                           teacher_steps=payload.pop('steps'), samples=len(x), stage=stage,
                           actor={k:v.cpu() for k,v in student.state_dict().items()})
            p.save(path,payload)
            print(stage,len(x),args.device,flush=True)
        for path in [BASE,args.teacher,out/'teacher_student.pt',out/'dagger_student.pt']:
            report['scores'][str(path)] = validate(pool,val,path)
            (out/'validation.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('teacher',type=Path)
    cli.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    cli.add_argument('--workers',type=int,default=16)
    cli.add_argument('--epochs',type=int,default=6)
    distill(cli.parse_args())
