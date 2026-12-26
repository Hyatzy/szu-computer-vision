"""[INPUT] 手机原片、五种成像条件下的轮廓与读数、Depth8 标注、排除重复房间后的校准权重与逐图成绩、NYU 统计和 HTML 模板。
[OUTPUT] 只读、自包含的交互复核页。全程离线，照片缩略图不带 EXIF。
[POS] 先在原片施加实测条件再缩略。按条件、测点关联实测表。共用一组前向结果复核四种深度图。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import json
from pathlib import Path
import cv2
import numpy as np
from auto_paper import VARIANTS, perturb
from paper import table, ROOT, TAGS, OUT
from multiscene import DATA, create_model, metrics
from calibrator import fix, SEED, unpack_file
from nyu_eval import features, summarized
from score_nyu import models, corrected
from external import EXTERNAL

RES=ROOT/'results'
NYU=RES/'nyu'
TRANSFER={'fiveband':('median5',.1),'autobase':('single',0.)}


def jpeg(image,max_w):
    h,w=image.shape[:2]
    if w>max_w:
        image=cv2.resize(image,(max_w,round(max_w*h/w)),interpolation=cv2.INTER_AREA)
    ok,buf=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])
    assert ok
    return 'data:image/jpeg;base64,'+base64.b64encode(buf).decode()


def phone_variants():
    # 每幅原片只解码一次。缩略图在亮度、JPEG 或模糊变化之后生成。
    images={v:[] for v in VARIANTS}
    for path in sorted((ROOT/'photos').glob('*.jpg'))[:2]:
        image=cv2.imread(str(path))
        assert image.shape==(3072,4096,3)
        for v in VARIANTS:
            images[v].append(jpeg(perturb(image,v),980))
    auto=table(OUT/'auto_points.csv')
    boxes={(r['variant'],r['scene'],r['box']):r for r in table(OUT/'auto_detections.csv')}
    ground=[r for r in table(OUT/'ground_points.csv') if r['method']=='vertical' and float(r['dy'])==0]
    network=table(OUT/'photometric.csv')
    filtered=table(OUT/'filter_pred.csv')
    scores=table(OUT/'filter_scores.csv')
    variants={}
    shifts={}

    def ordered(rows,variant):
        group=sorted((r for r in rows if r['variant']==variant),key=lambda r:r['target'])
        assert [r['target'] for r in group]==TAGS
        return group

    for v in VARIANTS:
        papers=ordered(auto,v)
        feet=ordered(ground,v)
        contours=[]
        for r,g in zip(papers,feet):
            assert r['box']==g['box']
            box=boxes[v,r['target'][0],r['box']]
            contours.append([[round(float(box[f'x{i}']),2),round(float(box[f'y{i}']),2)] for i in range(4)])
        predictions={'auto'+key:[float(r[key+'_m']) for r in papers] for key in ('front','pose')}
        predictions['plane']=[float(r['pred_m']) for r in feet]
        for name,(method,blur) in TRANSFER.items():
            group=ordered((r for r in network if r['method']==method and float(r['blur'])==blur),v)
            assert all(r['source']!=r['target'][0] for r in group)
            values=[float(r['pred_m']) for r in group]
            if v=='original':
                # 核对重跑的误差后，原图保留平移实验零位的全部小数。
                center=sorted((r for r in filtered if r['method']==method and float(r['blur'])==blur
                               and r['dx']==r['dy']=='0'),key=lambda r:r['target'])
                assert [r['target'] for r in center]==['A','B']
                saved=[float(r[k]) for r in center for k in ('p1','p2','p3')]
                np.testing.assert_allclose(values,saved,atol=1.e-4,rtol=0)
                values=saved
                score,=(r for r in scores if r['method']==method and float(r['blur'])==blur)
                shifts[name]=[float(score[k]) for k in ('mean25','max25')]
            predictions[name]=values
        assert len(images[v])==2
        variants[v]=dict(images=images[v],contours=contours,predictions=predictions)
    return variants,shifts


def phone():
    original=table(RES/'points.csv')
    coord=[[int(r['x']),int(r['y'])] for r in original]
    assert [r['scene']+r['id'] for r in original]==TAGS
    variants,shifts=phone_variants()
    base=variants.pop('original')
    corrected=table(OUT/'joint_points.csv')
    h=[[float(r['height_px']) for r in table(OUT/'joint_estimates.csv') if r['model']==key]
       for key in ['far','joint']]
    options={size:[float(r[size]) for r in original] for size in ('384','768')}
    for mode,key in [('pnp','pose'),('front','front'),('transfer','network')]:
        group=[r for r in corrected if r['model']=='joint' and r['method']==key]
        assert [r['target'] for r in group]==TAGS
        options[mode]=[float(r['pred_m']) for r in group]
    options.update(base['predictions'])
    edges=table(OUT/'edge_points.csv')
    for key in ['front','pose']:
        part=[r for r in edges if r['method']=='color' and r['estimator']==key]
        assert [r['target'] for r in part]==TAGS
        options['color'+key]=[float(r['pred_m']) for r in part]
    forecast=next(r for r in table(OUT/'edge_network.csv')
                  if r['method']=='color' and r['dx']==r['dy']=='0')
    options['colortransfer']=[float(forecast[k]) for k in TAGS]
    ensemble=table(OUT/'offset_points.csv')
    for method in ('single','cross5','median25'):
        center=next(r for r in ensemble if r['method']==method and r['estimate']=='front'
                    and r['dx']==r['dy']=='0')
        options[method]=[float(center[k]) for k in TAGS]
    for size in ['640','768']:
        part=[r for r in table(OUT/'phone_points.csv') if r['h']==r['w']==size and
              r['lens']=='original' and r['flip']=='0' and r['reference']=='raw']
        options['direct'+size]=[float(r['raw']) for r in part]
    return dict(images=base['images'],coords=coord,contours=base['contours'],heights=h,
                truth=[float(r['meters']) for r in original],predictions=options,
                variants=variants,shifts=shifts)


def rgbd():
    # 学习校准须加载排除重复房间的分支。四张训练图为每种方法各定一个倍率。
    fix(SEED)
    cfg=json.loads((EXTERNAL/'config.json').read_text())
    trained=table(EXTERNAL/'development.csv')
    assert len(trained)==cfg['training']==792
    assert set(cfg['excluded'])=={r['room'] for r in table(NYU/'overlap.csv')}
    assert set(cfg['excluded']).isdisjoint(r['room'] for r in trained)
    model=create_model()
    nets=models(directory=EXTERNAL)
    modes=[('square768','fixed'),('square640_flip','four'),('single','four'),('fusion','four')]
    scores={(r['frame'],r['method'],r['adapt']):r for r in table(EXTERNAL/'per_image.csv')}
    original=table(OUT/'depth8_per_image.csv')
    result=[]

    def color(z,upper):
        gray=np.clip((z-.5)/(upper-.5)*255,0,255).astype(np.uint8)
        return jpeg(cv2.applyColorMap(gray,cv2.COLORMAP_VIRIDIS),520)
    for i,path in enumerate(sorted((DATA/'images/val').glob('*.jpg')),1):
        im=cv2.imread(str(path))
        z=cv2.imread(str(DATA/'depth/val'/(path.stem+'.png')),-1).astype(float)/1000
        valid=np.isfinite(z)&(z>0)
        raw,aux=features(model,im)
        learned=corrected(nets,unpack_file(summarized(raw,im,aux)),raw)
        rows=[scores[f'V{i}',name,adapt] for name,adapt in modes]
        factors=[float(r['k']) for r in rows]
        assert factors[0]==1 and (not result or factors==result[0]['k'])
        for r,stage in zip(rows[:2],('raw','train')):
            old,=(q for q in original if q['image']==path.stem and q['method']==r['method'] and q['cal']==stage)
            assert old['frame']==r['frame']
            for key in ('k','mae','delta1'):
                np.testing.assert_allclose(float(r[key]),float(old[key]),rtol=2e-5)
        calibrated=[raw[2],learned['single'],learned['fusion']]
        preds=[raw[0]]+[p.astype(float)*k for p,k in zip(calibrated,factors[1:])]
        for p,r in zip(preds,rows):
            assert r['sensor']==path.name[:3] and int(r['n'])==valid.sum()
            actual=metrics(z[valid],p[valid])
            for key in ('mae','rmse','absrel','delta1'):
                np.testing.assert_allclose(actual[key],float(r[key]),atol=1e-5 if key=='delta1' else 2e-6)
        # 沿用原始与翻转对照的归一化范围。切换校准方法时色标固定。
        upper=3 if i==4 else int(np.ceil(max(np.percentile(q[valid],99) for q in [z]+preds[:2])))
        result.append(dict(photo=jpeg(im,480),ref=color(z,upper),k=factors,
                   maps=[color(p,upper) for p in preds],mae=[float(r['mae']) for r in rows],
                   n=int(valid.sum()),d1=[float(r['delta1']) for r in rows],upper=upper))
    assert len(result)==4
    return result


def scenes():
    rows=table(NYU/'metrics.csv')
    result=[]
    methods=['square768','square640_flip_d8','rect768_flip_d8','single','fusion']
    for reference in ('filled','raw'):
        for subset in ('all','disjoint'):
            parts=[r for r in rows if r['reference']==reference and r['subset']==subset]
            for method in methods:
                row=next(r for r in parts if r['method']==method)
                keys=('mae','absrel','delta1','images','rooms','room_gain','improved','diff','lo','hi')
                result.append(dict(source=reference,subset=subset,method=method,
                                   **{k:float(row[k]) for k in keys}))
    return result


def main(output,small):
    payload=dict(phone=phone(),depth=rgbd(),nyu=[] if small else scenes())
    text=Path(__file__).with_name('review.html.in').read_text(encoding='utf-8')
    assert text.count('@@DATA@@')==1
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    output.write_text(text.replace('@@DATA@@',encoded),encoding='utf-8')
    print('已生成',output,output.stat().st_size,'字节')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='重建本地复核页')
    parser.add_argument('--small',action='store_true',help='只显示手机与 Depth8 两项实验')
    parser.add_argument('--out',type=Path,default=RES/'review.html')
    args=parser.parse_args()
    main(args.out,args.small)
