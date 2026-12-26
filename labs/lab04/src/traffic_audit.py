"""[INPUT] 外测的参考清单、逐帧预测和已汇总的分数，完整包另含检测候选。
[OUTPUT] 独立核对五种方法的评分分母、轨迹均值和报警，拆开时差与漏报。
[POS] 仅使用标准库。按原始坐标重算，不调用主评测器的任何函数。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
METHODS = ('perspective','flow','refresh','no_detector','identity')


def verify_files(base):
    for manifest in ('evaluation.sha256','course.sha256'):
        for line in (PROJECT/manifest).read_text().splitlines():
            value, path = line.split('  ')
            data = (PROJECT/path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == value, path
    sha = hashlib.sha256((PROJECT/'detector/yolo26n.pt').read_bytes()).hexdigest()
    detections = 0
    for row in read(base,'inputs'):
        k = row['seq']
        with gzip.open(base/'proposals'/(k+'.json.gz'),'rt') as f:
            cache = json.load(f)
        assert cache['seq']==k and cache['images_sha256']==row['images_sha256'], k
        assert cache['weights_sha256']==sha, k
        assert len(cache['boxes'])==int(row['frames']), k
        detections += sum(map(len,cache['boxes']))
    print('代码、协议、权重与候选图像摘要一致，检测候选共',detections,'个。')


def read(root,table):
    with (root/(table+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def assess(records, item):
    """只在参考目标有标注的时刻计分。用首次触及中线的帧号重算报警。"""
    seed = records[0]
    assert int(seed['frame'])==int(item['start']) and seed['seed']=='1'
    assert len(records)-1==int(item['n']) and int(records[-1]['frame'])==int(item['end'])
    side = float(seed['gy'])+float(seed['gv'])-540
    enabled = seed['seq'].startswith('U') and abs(side)>=10
    signal = {}
    ratios = []
    wrong = set()
    last = int(seed['frame'])
    missing = 0
    for r in records[1:]:
        frame = int(r['frame'])
        assert r['seed']=='0' and frame>last
        last = frame
        present = float(r['pv'])>float(r['py'])
        score = float(r['intersection'])/float(r['union'])
        if not present:
            assert score==0
            missing += 1
        if float(r['rival_iou'])>max(.5,float(r['iou'])):
            wrong.add(frame)
        ratios.append(score)
        if enabled:
            for flag in ('g','p') if present else ('g',):
                at = float(r[flag+'y'])+float(r[flag+'v'])
                if (at>=540 if side<0 else at<=540):
                    signal.setdefault(flag,frame)
    sustain = any(t+1 in wrong and t+2 in wrong for t in wrong)
    assert int(item['sustained'])==sustain and int(item['wrong'])==len(wrong)
    assert int(item['missing'])==missing
    result = statistics.fmean(ratios)
    assert math.isclose(result,float(item['iou']),abs_tol=2e-9)
    assert int(item['line_eligible'])==enabled
    assert (str(signal.get('g','')),str(signal.get('p','')))==(item['gt'],item['alarm'])
    return result,(signal.get('g'),signal.get('p')) if enabled else None


def alarm_errors(trials,tol):
    n = Counter()
    for gt,pred in trials:
        if gt is None:
            n['quiet' if pred is None else 'false_start'] += 1
        elif pred is None:
            n['silent_miss'] += 1
        elif abs(pred-gt)<=tol:
            n['hit'] += 1
        else:
            n['early' if pred<gt else 'late'] += 1
    assert sum(n.values())==len(trials)
    return {k:n[k] for k in ('hit','early','late','silent_miss','false_start','quiet')}


def audit(root):
    census = {r['seq']:r for r in read(root,'coverage')}
    ledgers = {(r['method'],r['seq'],r['vehicle']):r for r in read(root,'tracks')}
    checks = read(root,'lines')
    summary = read(root,'summary')
    assert set(census)=={r['seq'] for r in read(root,'inputs')}
    results = []
    for name in METHODS:
        trials = defaultdict(list)
        values = defaultdict(list)
        counts = defaultdict(Counter)
        with gzip.open(root/'frames'/(name+'.csv.gz'),'rt',encoding='utf-8',newline='') as raw:
            for (key,tid),group in itertools.groupby(csv.DictReader(raw),lambda r:(r['seq'],r['vehicle'])):
                rows = list(group)
                stat = ledgers.pop((name,key,tid))
                avg,pair = assess(rows,stat)
                subset = census[key]['split']
                assert subset==stat['split']
                values[subset,key[0]].append(avg)
                c = counts[key]
                c['eligible'] += 1
                c['scored'] += len(rows)-1
                if pair:
                    trials[subset].append((pair,avg,int(stat["sustained"])))
                    c['line_eligible'] += 1
                    c['crossings'] += pair[0] is not None
        for key,item in census.items():
            for k in ('eligible','scored','line_eligible','crossings'):
                assert int(item[k])==counts[key][k],(name,key,k)
        for item in summary:
            if item['method']==name:
                scores = values[item['split'],item['dataset'][0]]
                assert len(scores)==int(item['tracks'])
                assert math.isclose(statistics.fmean(scores),float(item['track_iou']),abs_tol=2e-9)
        for item in checks:
            if item['method']!=name:
                continue
            test = trials[item['split']]
            tol = int(item['tolerance'])
            counts = alarm_errors([x[0] for x in test],tol)
            hit = [(avg,iderr) for (gt,pred),avg,iderr in test if
                   gt is not None and pred is not None and abs(pred-gt)<=tol]
            assert len(hit)==counts['hit']
            counts['hit_below50'] = sum(avg<.5 for avg,_ in hit)
            counts['hit_sustained'] = sum(err for _,err in hit)
            mistimed = counts['early']+counts['late']
            assert len(test)==int(item['checked']) and counts['hit']==int(item['tp'])
            assert counts['silent_miss']+mistimed==int(item['fn'])
            assert counts['false_start']+mistimed==int(item['fp'])
            results.append(dict(split=item['split'],method=name,tolerance=tol,**counts))
    assert not ledgers and len(results)==len(checks)
    return results


def comparisons(root):
    """用已核对的同车均值，显示融合相对每项对照的逐车变化。"""
    groups = defaultdict(lambda:defaultdict(dict))
    for r in read(root,'tracks'):
        key = r['seq'],r['vehicle']
        groups[r['split'],r['seq'][0]][r['method']][key] = r
    output = []
    for (split,kind),methods in sorted(groups.items()):
        new = methods['identity']
        for name in METHODS[:-1]:
            old = methods[name]
            assert new.keys()==old.keys()
            diff = [float(new[k]['iou'])-float(old[k]['iou']) for k in new]
            identity = [int(new[k]['sustained'])-int(old[k]['sustained']) for k in new]
            output.append(dict(split=split,dataset=kind,baseline=name,method='identity',
                               tracks=len(new),higher=sum(v>0 for v in diff),
                               lower=sum(v<0 for v in diff),equal=diff.count(0.),
                               mean_gain=format(statistics.fmean(diff),'.9g'),
                               median_gain=format(statistics.median(diff),'.9g'),
                               new_sustained=identity.count(1),removed_sustained=identity.count(-1)))
    return output


def check(path,name,rows,write):
    if write:
        with (path/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    assert read(path,name)==[{k:str(v) for k,v in r.items()} for r in rows]


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=PROJECT/'outputs/real')
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--full',action='store_true',help='完整包校验代码、权重和检测输入')
    a = parser.parse_args()
    if a.full:
        verify_files(a.output)
    check(a.output,'alarm_errors',audit(a.output),a.write)
    check(a.output,'vehicle_pairs',comparisons(a.output),a.write)
    print('已独立逐帧核对评分分母、车辆均值、错跟与报警类别。')
