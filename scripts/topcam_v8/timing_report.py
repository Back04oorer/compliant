"""Verify paired offline test rows and summarize the 5090 timing experiment."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path('outputs/pose_student/timing_10')
OLD = ROOT.parent/'latency_09'
CANDIDATE = 'curve5/ppo_000'
B = 'fitB/dagger_student'
BUNDLE = Path('outputs/legion_live_08_20261215/v3/outputs/topcam_fp_compliant_08_100hz')
MODELS = {'base': BUNDLE/ROOT.parent/'topcam_center_20x30_02/fit/student.pt',
          B: OLD/(B+'.pt'), CANDIDATE: ROOT/(CANDIDATE+'.pt')}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stats(rows):
    def middle(field, successes=False):
        data = [r[field] for r in rows if r.get(field) is not None and (not successes or r['success'])]
        return round(median(data),3) if data else None
    return dict(n=len(rows),passed=sum(r['success'] for r in rows),
                measured=sum(r['measured'] for r in rows),
                active=sum(r['active']>0 for r in rows),
                active_passed=sum(r['active']>0 and r['success'] for r in rows),
                passed_without_response=sum(r['active']==0 and r['success'] for r in rows),
                guard=sum('柔顺响应超出' in r['result'] for r in rows),
                top=sum(bool(r.get('top')) for r in rows),
                lost_contact=sum(r.get('contact_all') is False for r in rows),
                median_rise_width_mm=middle('width_at_rise_mm'),
                median_success_s=middle('measured_s',True))


def paired(cache,files,kind):
    registers = json.loads(cache.read_text())['records']
    seeds = [r['seed'] for r in registers]
    clocks = [r for r in json.loads((ROOT/'fit.json').read_text()) if r['group']=='P']
    clock = {s:clocks[i%2] for i,s in enumerate(seeds)}
    by_model = {n:{} for n in MODELS}
    expected = {n:digest(path) for n,path in MODELS.items()}
    for path in files:
        report = json.loads(path.read_text())
        if not report.get('complete',True) or report['cache']!=digest(cache):
            raise ValueError(f'Incomplete or mismatched cache in {path}')
        if Path(report['bundle'])!=(BUNDLE/'sim/piper_fast_grasp/legion_live.py').resolve():
            raise ValueError(f'Unexpected controller in {path}')
        for r in report['rows']:
            n,s,t = r['name'],r['seed'],r['jaw_ms']
            if r['wait'] or report['models'][n]!=expected[n]:
                raise ValueError(f'Unexpected actor or wait in {path}')
            if t==76 and (report['timing']!=digest(ROOT/'fit.json') or r['clock']!=clock[s]['bag']):
                raise ValueError(f'Unexpected cadence in {path}')
            key = (s,t,r['axis'],r['newtons'],r.get('duration'),r.get('onset'),
                   r['tick_ms'],r.get('delay'),r.get('camera_lag'))
            if key in by_model[n] or bool(key[3])!=(kind!='clean'):
                raise ValueError(f'Duplicate or mismatched trial in {path}')
            by_model[n][key] = r
    reference = by_model['base'].keys()
    if any(r.keys()!=reference for r in by_model.values()):
        raise ValueError(f'Unpaired {kind} trials')
    number,profiles,repeats = {'clean':(96,[76,78,110,140],1),'push':(16,[76,78,140],6),
                               'sweep':(24,[76],6)}[kind]
    for t in profiles:
        ids = [k[0] for k in reference if k[1]==t]
        if sorted(ids)!=sorted(seeds[:number]*repeats) or len(ids)!=number*repeats:
            raise ValueError(f'Incomplete {kind} profile {t}')
    if len(reference)!=number*len(profiles)*repeats:
        raise ValueError('Unexpected additional profile')
    return [r for rows in by_model.values() for r in rows.values()]


def summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['name'],r['jaw_ms']].append(r)
    return {name:{tau:stats(group) for (n,tau),group in sorted(grouped.items()) if n==name}
            for name in MODELS}


def motion(report,reference):
    """Replay same-clock pairs and measure signed separation at release."""
    if not report['complete'] or len(report['rows'])!=112:
        raise ValueError('Expected 16 clean and 96 perturbed traces')
    def key(r):
        return r['seed'],r['axis'],r['newtons']
    clean = {r['seed']:dict((t,xyz) for t,*xyz in r['tip_path'])
             for r in report['rows'] if not r['newtons']}
    original = {key(r):r for r in reference if r['name']==CANDIDATE and r['jaw_ms']==76
                and r['seed'] in clean}
    if len(clean)!=16 or len(original)!=112:
        raise ValueError('Unexpected trace layout set')
    result = []
    for r in report['rows']:
        expected = original.pop(key(r))
        if any(r[k]!=expected[k] for k in ('name','clock','onset','duration','wait','active','success','steps')):
            raise ValueError('Motion test changed the original trial')
        if not r['newtons']:
            continue
        baseline = clean[r['seed']]
        path = {t:xyz for t,*xyz in r['tip_path']}
        start,end = r['first_force_ms'],r['last_force_ms']
        if path[start]!=baseline[start]:
            raise ValueError('Position differs before force onset')
        axis = 'XYZ'.index(r['axis'])
        signed = (path[end][axis]-baseline[end][axis])*(1 if r['newtons']>0 else -1)
        result.append(dict(r,delta_mm=round(signed,3)))
    return result


def displacement(rows):
    return dict(n=len(rows),median_mm=round(median(r['delta_mm'] for r in rows),3),
                positive=sum(r['delta_mm']>0 for r in rows),
                positive_active_passed=sum(r['delta_mm']>0 and r['yielding_ms']>0 and r['success']
                                           for r in rows))


def main():
    new = ROOT/'poses/unseen.json'
    old = ROOT.parent/'topcam_center_20x30_01/poses/test.json'
    report = dict(candidate=str(MODELS[CANDIDATE]),method='distillation + parameter search before PPO updates',
                  models={n:digest(p) for n,p in MODELS.items()},timing=digest(ROOT/'fit.json'),
                  source=digest(ROOT/'warm4/init.pt'),configuration='curve5/config.json')
    reference = []
    for kind,first,second in [
        ('clean',['control','newclean'],['heldB3','oldtiming','repeat2']),
        ('push',['pushed3'],['pushB2','oldpushclock','repeatPush'])
    ]:
        a = paired(new,[ROOT/(f+'.json') for f in first],kind)
        b = paired(old,[(OLD if i==0 else ROOT)/(f+'.json') for i,f in enumerate(second)],kind)
        report[kind] = dict(unseen=summary(a),previous=summary(b),combined=summary(a+b))
        reference.extend(a+b)
    traces = []
    for path,cache in [('motionNew.json',new),('motionOld.json',old)]:
        batch = json.loads((ROOT/path).read_text())
        if (batch['cache']!=digest(cache) or batch['models'][CANDIDATE]!=report['models'][CANDIDATE]
                or batch['timing']!=report['timing']):
            raise ValueError(f'Trace metadata mismatch in {path}')
        traces.extend(motion(batch,reference))
    report['at_release'] = {'all':displacement(traces)}
    for f in [5,10]:
        report['at_release'][f] = displacement([r for r in traces if abs(r['newtons'])==f])
    for axis in 'XYZ':
        for sign in [-1,1]:
            label = ('+' if sign>0 else '-')+axis
            report['at_release'][label] = displacement(
                [r for r in traces if sign*r['newtons']>0 and r['axis']==axis])
    sweep = paired(new,[ROOT/'extended.json'],'sweep')
    report['sweep'] = {}
    for name in MODELS:
        report['sweep'][name] = {}
        for dur in [7,36,71,143]:
            rows = [r for r in sweep if r['name']==name and r['duration']==dur]
            if len({(r['axis'],r['newtons']) for r in rows})!=36 or len(rows)!=36:
                raise ValueError('Incomplete direction and force grid')
            report['sweep'][name][dur*14] = dict(stats(rows),actual_ms=median(r['applied_ms'] for r in rows),
                at_time_limit=sum((r['limit_elapsed_ms'] or 0)>=750 for r in rows),
                during_load=sum(r['yielding_ms']>0 for r in rows))
    (ROOT/'selected.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    for k in ('clean','push'):
        for n,profiles in report[k]['combined'].items():
            print(k,n,[(tau,r['passed'],r['active'],r['active_passed']) for tau,r in profiles.items()])


if __name__=='__main__':
    main()
