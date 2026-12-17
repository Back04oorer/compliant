"""Offline estimator metrics. No motor paths and no use of future targets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .legion_data import T, U, Q, V, digest, records, trials
from .legion_observer import model, windows, predict, gate, V7, V7_DIGEST
from .mit_fp_vision import plant
from .residual_observer import measurements, observer
from .residual_policy import TransitResponse, weak_compensation
from .residual_student import FreeMotion


def checkpoint(path):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    if ck['actor_sha256']!=V7_DIGEST or digest(V7)!=V7_DIGEST:
        raise ValueError('Actor mismatch')
    net = model(ck['history'])
    net.load_state_dict(ck['model'])
    return net.eval(),ck


def configure(src,dest,steps=3,threshold=.65):
    """Keep the observer weights unchanged and freeze validation-selected settings."""
    if steps<1 or not 0.<threshold<1.:
        raise ValueError('Invalid confirmation parameters')
    _,ck = checkpoint(src)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('xb') as f:
        torch.save(dict(ck,confirm=steps,threshold=threshold),f)


def inference(net,ck,a):
    h = ck['history']
    x = windows(a if ck.get('reference') else a[:,:,:23],h)
    raw,prob = predict(net,x.flatten(0,1))
    raw = raw.reshape(a.shape[0],-1,3)
    prob = prob.reshape(a.shape[0],-1)
    ok = (a[:,:,T].diff(dim=1)>0)&(a[:,:,T].diff(dim=1)<=.025)
    valid = torch.nn.functional.pad(ok.unfold(1,h-1,1).all(2),(h-1,0))
    raw = torch.nn.functional.pad(raw,(0,0,h-1,0))
    prob = torch.nn.functional.pad(prob,(h-1,0))
    steps = ck.get('confirm',1)
    if steps>1:
        # Confidence over a trailing window, attenuated if directions cancel.
        # This changes only the load estimate, not PPO or its admittance logic.
        score = torch.nn.functional.pad(prob*valid,(steps-1,0)).unfold(1,steps,1)
        force = torch.nn.functional.pad(raw*valid[:,:,None],(0,0,steps-1,0)).unfold(1,steps,1)
        coherence = force.sum(-1).norm(dim=2)/force.norm(dim=2).sum(-1).clamp_min(1e-6)
        prob = torch.minimum(prob*1.25,score.mean(-1)*coherence)
    return raw,prob*valid,valid


def triggered(est, valid):
    """Run V7's open-jaw trigger, including weak compensation. No force labels."""
    n = len(est)
    response = TransitResponse(torch.full((n,),40.),touch=True,responsive=True,wide=True)
    # Masks upstream restrict comparisons to open-jaw approaches above 32 mm.
    x = torch.zeros(n,12)
    x[:,7],x[:,2] = 1.8,1.2
    quiet = torch.zeros(n)
    left = torch.zeros(n)
    result = []
    for force,ok in zip(est.transpose(0,1),valid.T):
        quiet = torch.where((force.norm(dim=1)<.015)&ok,quiet+1,0.)
        left = torch.where(~ok,0.,torch.where(quiet>=3,4.,(left-(response.mix==0).float()).clamp_min(0)))
        force = torch.where((left>0)[:,None],weak_compensation(force),force)
        response.observe(x,force)
        result.append(response.mix>0)
    return torch.stack(result,1)


def pair(x, eligible):
    return [int((x&eligible).sum()),int(eligible.sum())]


def summary(raw,prob,valid,cut,d):
    use = d['valid']
    est = gate(raw,prob,cut)*valid[:,:,None]
    active = triggered(est,valid)
    t = (d['raw'][:,:,T]*1000).round().long()
    mag = d['load'].norm(dim=1)
    never = (mag==0)&((t*use).amax(1)>=200)
    pre = ((t<=d['onset'][:,None])&active&use).any(1)
    delay = t-d['onset'][:,None]
    on = (delay>0)&(t<=d['end'][:,None])&use
    stable = on&(delay>=100)&(mag[:,None]>0)
    error = (est-d['force']).norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(est,d['force'],dim=-1)
    correct = (cosine>=.5)&(est.norm(dim=-1)>=.5)&active
    first = torch.where(on&correct,delay,10000).amin(1)
    eligible = (mag>0)&(d['end']-d['onset']>=150)&((delay*use).amax(1)>=150)
    hits = (first<=150)&~pre
    post = (t-d['end'][:,None]>=100)&use&(mag[:,None]>0)
    def rmse(mask):
        return round(float(error[mask].square().mean().sqrt()),3)
    def details(group):
        eligible_group = group&eligible
        selected = group[:,None]&stable
        return dict(detect=pair(hits,eligible_group), early=pair(pre,eligible_group),
                    median_ms=float(first[hits&eligible_group].float().median()) if (hits&eligible_group).any() else None,
                    stable_rmse=rmse(selected) if selected.any() else None,
                    quiet=pair((active&use).any(1),never&group))
    return dict(all_rmse=rmse(use),n=int(use.sum()),coverage=pair(valid,use),
                quiet_raw_p95=round(float(raw.norm(dim=2)[never[:,None]&use&valid].quantile(.95)),3),
                after100_estimate=pair(est.norm(dim=-1)>.5,post),
                overall=details(mag>=0),
                by_n={k:details((mag-k).abs()<.1) for k in [2,5,10,14,18,20]},
                hybrid=details(d['source']<.36), recorded_commands=details((d['source']>=.36)&(d['source']<.64)),
                other_motions=details(d['source']>=.64))


def baseline(a,free,old):
    raw = torch.zeros(len(a),3)
    data = torch.tensor(a,dtype=torch.float32)
    for i in range(1,len(a)):
        last = data[i-1:i]
        v0 = free.velocity(a[i-1,Q],a[i-1,V],a[i-1,U],a[i-1,23])
        f = measurements(last[:,Q],last[:,V],last[:,U],data[i:i+1,V],torch.tensor(v0[None],dtype=torch.float32))
        raw[i] = old(f)[0]*10.
    return raw[None]


def replay(root,part,method,cut,net=None,ck=None):
    seq = records(root,part)
    runs = {m['bag']+'_'+str(m['trial']):rows for m,rows in trials(root/'trials.jsonl.gz')}
    ref = np.load(root/f'ref_{part}.npz')
    legacy = net is None
    if legacy:
        free = FreeMotion(plant())
        old = observer(3,wide=True).eval()
        old.load_state_dict(torch.load(V7,map_location='cpu',weights_only=True)['observer'])
    def evaluate(name):
        if legacy:
            a = seq[name].copy()
            if method=='packet':
                for j,r in enumerate(runs[name][:len(a)]):
                    a[j,Q],a[j,V],a[j,23] = r['q_in'],r['qd_in'],r['width_in']
                    a[j,T] = r['feedback_time']-runs[name][0]['feedback_time']
            raw = baseline(a,free,old)
            valid = torch.tensor(np.r_[False,abs(np.diff(a[:,T])-.01)<.001])[None]
            prob = torch.ones_like(valid,dtype=torch.float32)
        else:
            a = torch.tensor(ref[name],dtype=torch.float32)[None]
            raw,prob,valid = inference(net,ck,a)
        pred = gate(raw,prob,cut)*valid[:,:,None]
        active = triggered(pred,valid)
        return dict(name=name, n=valid.numel(), valid=int(valid.sum()), trigger=bool(active.any()),
                    first=int(torch.where(active[0])[0][0]) if active.any() else None,
                    positive=int((pred.norm(dim=-1)>.5).sum()),
                    p95=round(float(pred.norm(dim=-1)[valid].quantile(.95)),3) if valid.any() else None,
                    raw_p95=round(float(raw.norm(dim=-1)[valid].quantile(.95)),3) if valid.any() else None,
                    max=round(float(pred.norm(dim=-1).max()),3))
    results = [evaluate(k) for k in seq]
    # Longer free-motion recordings are stress checks only (different acquisition mode).
    motion = [] if legacy else [evaluate(k) for k in ref.files if '_ep_' in k]
    ref.close()
    def counts(g):
        return dict(episodes=len(g),triggered=sum(s['trigger'] for s in g),n=sum(s['n'] for s in g),
                    valid=sum(s['valid'] for s in g), positive=sum(s['positive'] for s in g))
    return dict(grasp=counts(results),clips=results, next=counts(motion))


@torch.inference_mode()
def audit(args):
    torch.set_num_threads(2)
    root = args.root
    folder = root/args.simulation
    d = torch.load(folder/(args.part+'_00.pt'),map_location='cpu',weights_only=True)
    stats = {}
    for method in args.models:
        net = ck = None
        if method in ('packet','legacy','legacy_all'):
            raw = torch.load(folder/('legacy_'+args.part+'.pt'),map_location='cpu',weights_only=True)
            dt = d['raw'][:,:,T].diff(dim=1)
            valid = (abs(dt-.01)<.001) if method=='legacy' else (dt>0)
            valid = torch.nn.functional.pad(valid,(1,0))
            prob = torch.ones_like(valid,dtype=torch.float32)
            cut = 0.
        else:
            net,ck = checkpoint(root/method/'observer.pt')
            raw,prob,valid = inference(net,ck,d['raw'])
            cut = ck['threshold']
        result = {'cut':cut}
        if method!='packet':
            result['sim'] = summary(raw,prob,valid,cut,d)
            if args.sweep and net is not None:
                result['sweep'] = {str(c):summary(raw,prob,valid,c,d) for c in (.40,.50,.55,.60,.65,.70,.75,.80,.85,.90)}
        if method!='legacy_all':
            result['real'] = replay(root,args.part,method,cut,net,ck)
        stats[method] = result
        print(method, result.get('real',{}).get('grasp'), result.get('sim',{}).get('overall'),
              '2N',result.get('sim',{}).get('by_n',{}).get(2,{}).get('detect'),flush=True)
    args.output.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('part',choices=('test','valid'))
    cli.add_argument('output',type=Path)
    cli.add_argument('models',nargs='+')
    cli.add_argument('--sweep',action='store_true')
    cli.add_argument('--simulation',default='pairs02')
    audit(cli.parse_args())
