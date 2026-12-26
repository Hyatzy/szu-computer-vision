"""[INPUT] 按编号排序的第一张 NYU 非重叠测试 RGB、预存校准参数。
[OUTPUT] 同一张图的原始、单次校准和五次校准耗时、线程数及独立路径一致性。
[POS] 仅做部署对照。计时包含预处理、模型推理和校准，排除加载与文件写入。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from apply_calibration import infer
from calibrator import MODES, SEED, fix, load_small
from multiscene import create_model, predict
from nyu_eval import NYU, cached, opened, bgr, write
from score_nyu import models, table, corrected

REPEAT=12
NAMES=('square768','single','fusion')


def main(folder):
    fix(SEED)
    idx=min(int(r['idx']) for r in table(NYU/'split.csv')
            if r['partition']=='test' and r['shared']=='0')
    with opened(folder) as h:
        img=bgr(h,idx)
    net=create_model()
    branches=models()
    main_maps=cached(folder,idx)
    expected=corrected(branches,load_small(folder,idx),main_maps)
    expected['square768']=main_maps[0]
    counts={mode:sum(p.numel() for p in branches[mode][0].parameters()) for mode in MODES}
    counts['square768']=0
    def run(name):
        if name=='square768':
            return predict(net,img,single=True)[0]
        return infer(net,img,name,{name:branches[name]})[1]

    rows=[]
    for trial in range(-2,REPEAT):
        rot=trial%len(NAMES)
        for order,name in enumerate(NAMES[rot:]+NAMES[:rot]):
            start=time.perf_counter_ns()
            z=run(name)
            elapsed=(time.perf_counter_ns()-start)/1e6
            np.testing.assert_allclose(z,expected[name],atol=3e-5,rtol=1e-4)
            rows.append(dict(idx=idx,method=name,trial=trial,order=order,warmup=int(trial<0),
                             threads=torch.get_num_threads(),ms=elapsed,
                             max_difference_m=float(np.max(abs(z-expected[name])))))
    threads,={r["threads"] for r in rows}
    print("推理时 CPU 线程数",threads,flush=True)
    summary=[]
    for name in NAMES:
        a=[r['ms'] for r in rows if r['method']==name and not r['warmup']]
        assert len(a)==REPEAT
        n=len(branches[name]) if name in branches else 0
        row=dict(idx=idx,method=name,calls=5 if name=='fusion' else 1,
                 parameters=counts[name]*n,heads=n,threads=threads,warmup=2,n=len(a),
                 median_ms=np.median(a),p10_ms=np.quantile(a,.1),p90_ms=np.quantile(a,.9))
        summary.append(row)
        print(name,'中位数（毫秒）',round(row['median_ms'],2),flush=True)
    write(NYU/'timing.csv',rows)
    write(NYU/'latency.csv',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='单图真实 CPU 计时及校准入口一致性检查')
    parser.add_argument('folder',type=Path,help='NYU 数据和预测缓存目录')
    main(parser.parse_args().folder)
