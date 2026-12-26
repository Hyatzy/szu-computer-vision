"""[INPUT] 排除 Depth8 同房间后训练的 NYU 分支、Depth8 原始训练和验证图。
[OUTPUT] 跨数据集和按来源校准的逐图记录。原始四图不参与模型拟合。
[POS] 分开检验不调尺度、四训练图共享尺度和同一来源两图尺度。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import json
import cv2
import numpy as np
from nyu_eval import NYU, features, summarized, write
from score_nyu import models, corrected, table
from calibrator import fix, unpack_file, SEED
from multiscene import DATA, OUT, create_model, metrics, pool

EXTERNAL=NYU/'external'
METHODS=('square768','square640_flip','rect768_flip','single','fusion')


def calculate(model,nets,part):
    paths=sorted((DATA/'images'/part).glob('*.jpg'))
    assert len(paths)==4
    for i,f in enumerate(paths,1):
        im=cv2.imread(str(f))
        a,aux=features(model,im)
        maps=dict(zip(METHODS[:3],a[[0,2,4]]))
        maps.update(corrected(nets,unpack_file(summarized(a,im,aux)),a))
        ref=cv2.imread(str(DATA/'depth'/part/(f.stem+'.png')),-1).astype(float)/1000
        valid=np.isfinite(ref)&(ref>0)
        assert f.name[:3] in ('kv1','kv2')
        yield (i,f.name[:3],ref[valid],{m:maps[m][valid].astype(float) for m in METHODS})


def calibrate(train):
    # 各图先独立得到对数倍率。采样面积不影响图像在组内的权重。
    scales=[]
    for i,sensor,z,maps in train:
        for m,p in maps.items():
            scales.append(dict(method=m,sensor=sensor,frame=f'T{i}',k=np.exp(np.mean(np.log(z/p)))))
    write(EXTERNAL/'train_scales.csv',scales)
    params={}
    for m in METHODS:
        for key in ('kv1','kv2','all'):
            a=[r['k'] for r in scales if r['method']==m and (key=='all' or key==r['sensor'])]
            assert len(a)==(4 if key=='all' else 2)
            params[m,key]=np.exp(np.log(a).mean())
    return params


def main():
    fix(SEED)
    cfg=json.loads((EXTERNAL/'config.json').read_text())
    shared={r['room'] for r in table(NYU/'overlap.csv')}
    assert set(cfg['excluded'])==shared
    included=table(EXTERNAL/'development.csv')
    assert not {r['room'] for r in included}&shared
    assert {r['idx'] for r in included}=={r['idx'] for r in table(NYU/'split.csv')
                      if r['partition']=='train' and r['shared']=='0'}
    model=create_model()
    net=models(directory=EXTERNAL)
    scales=calibrate(calculate(model,net,'train'))
    results=[]
    for i,sensor,z,maps in calculate(model,net,'val'):
        for m,p in maps.items():
            for key,k in [('fixed',1.),('four',scales[m,'all']),('sensor',scales[m,sensor])]:
                row=dict(frame=f'V{i}',sensor=sensor,method=m,adapt=key,k=k,n=len(z),**metrics(z,p*k))
                results.append(row)
    write(EXTERNAL/'per_image.csv',results)
    summary=[]
    for m in METHODS:
        for option in ('fixed','four','sensor'):
            a=[r for r in results if r['method']==m and r['adapt']==option]
            assert len(a)==4
            row=dict(method=m,adapt=option,**pool(a),**{r['frame']:r['mae'] for r in a})
            if m in METHODS[:3] and option!='sensor':
                old=next(r for r in table(OUT/'depth8_summary.csv') if r['method']==m
                       and r['cal']==('raw' if option=='fixed' else 'train'))
                np.testing.assert_allclose(row['mae'],float(old['mae']),rtol=2e-5)
            summary.append(row)
            print(m,option,'MAE（厘米）',round(row['mae']*100,3))
    write(EXTERNAL/'metrics.csv',summary)


if __name__=='__main__':
    main()
