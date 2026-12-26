"""[INPUT] 原始照片清单、相机观测和五种渲染的分视角指标。
[OUTPUT] 校验图片与源图划分，记录另行排除七个相机观测的基准和分组均值。
[POS] 在独立进程内复核原有稀疏方法对筛点相机范围的敏感性。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import hashlib,csv
import numpy as np
from fit_scene import OUT,ROOT,_TEST,name,write,reference,near
import extend

def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))

def main():
    photos=read(ROOT/'sources.csv')
    assert len(photos)==31
    for p in photos:
        assert hashlib.sha256((ROOT.parent/p['file']).read_bytes()).hexdigest()==p['sha256']
    assert {p['original'].split('/')[-1] for p in photos if p['role']!='source'}=={name(v) for v in _TEST}
    scores=read(OUT/'scores.csv')
    assert len(scores)==35
    for row in scores:
        ids=[int(x) for x in row['source'].split()]
        assert ids==near(int(row['view']))[:5] and not set(ids).intersection(_TEST)
    # 旧版屏蔽三个原机位。添加四个检验机位后，另算七个都不参与可见性筛选的对照。
    extend.sources=[im for im in extend.model['images'].values() if im['name'] not in {name(i) for i in _TEST}]
    extend.pos=np.stack([-im['R'].T@im['t'] for im in extend.sources])
    strict=[]
    for i in _TEST:
        v=extend.render(name(i),extend.sphere,20)
        ref=reference(i)
        strict.append(dict(view=i,model='sparse_exclude7',**extend.metrics(v,ref),mse=np.mean((ref-v)**2)))
    write('exclude7.csv',strict)
    rows=[]
    for group,ids in [('original',[1,76]),('new',[6,12,65,72]),('six',[1,76,6,12,65,72])]:
        for method in ['nearest','sparse','sparse_exclude7','dense','trained','composite']:
            selected=[r for r in scores+strict if r['model']==method and int(r['view']) in ids]
            assert sorted(int(r['view']) for r in selected)==sorted(ids)
            avg={k:np.mean([float(r[k]) for r in selected]) for k in ('mse','psnr','ssim')}
            rows.append(dict(group=group,model=method,**avg))
    write('groups.csv',rows)
    print(rows[-6:])

if __name__=='__main__':main()
