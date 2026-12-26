"""[INPUT] 本目录保存的预测数组、测量记录和 CSV。
[OUTPUT] 自动测距、校准、图像分组、指标和点云的独立断言。只需要 NumPy。
[POS] 只读检查，既不加载模型，也不改写实验结果。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
CAL=RES/'calibration'
NYU=RES/'nyu'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check(x,y,tol=2e-6):
    np.testing.assert_allclose(x,y,atol=tol,rtol=tol)


def data(rows,key):
    return np.array([float(r[key]) for r in rows])


def select(rows,**criteria):
    return [r for r in rows if all(r[k]==str(v) for k,v in criteria.items())]


def single(rows,**criteria):
    found=select(rows,**criteria)
    assert len(found)==1,criteria
    return found[0]


def automatic():
    src=read(ROOT/'measurements.csv')
    truth={r['scene']+r['id']:r for r in src}
    f=float(single(read(CAL/'joint_cameras.csv'),model='joint')['f_px'])
    found=read(CAL/'auto_detections.csv')
    counts=read(CAL/'auto_counts.csv')
    points=read(CAL/'auto_points.csv')
    scores=read(CAL/'auto_scores.csv')
    assert {r['variant'] for r in scores}=={'original','dim','bright','jpeg','blur'}
    for row in scores:
        mode=row['variant']
        boxes=select(found,variant=mode)
        hits=select(points,variant=mode)
        assert len(boxes)==int(row['found']) and len(hits)==int(row['matched'])
        assert len(boxes)-len(hits)==int(row['extra'])
        assert len({r['target'] for r in hits})==len(hits)
        assert len({(r['target'][0],r['box']) for r in hits})==len(hits)
        for s in 'ABC':
            assert len(select(boxes,scene=s))==int(single(counts,variant=mode,scene=s)['n'])
        assert len(select(boxes,scene='C'))==int(row['negative_C'])
        for item in hits:
            key=item['target']
            ref=truth[key]
            det=single(boxes,scene=key[0],box=item['box'])
            q=np.array([[float(det[f'x{i}']),float(det[f'y{i}'])] for i in range(4)])
            a=np.roll(q,-1,axis=0)-q
            b=np.array([float(ref['x']),float(ref['y'])])-q
            assert np.all(a[:,0]*b[:,1]-a[:,1]*b[:,0]>0)
            check(.297*f/float(det['height_px']),float(item['front_m']))
            check(float(item['true_m']),float(ref['meters']))
            for method in ('front','pose'):
                check(float(item[method+'_m']),float(det[method+'_m']))
        for method in ('front','pose'):
            err=np.abs(data(hits,method+'_m')-data(hits,'true_m'))
            check(err,data(hits,'abs_'+method+'_m'))
            if len(err):
                check([err.mean(),err.max()],[float(row[method+'_mae']),float(row[method+'_max'])])
    print('整图定位、纸高测距、轮廓与实测点匹配及四种扰动一致')


def basic():
    measurements=read(ROOT/'measurements.csv')
    summary=read(RES/'summary.csv')
    z=data(measurements,'meters')
    for size in [384,768]:
        p=[]
        for row in measurements:
            grid=np.load(RES/(row['scene']+f'_{size}.npy'),mmap_mode='r')
            u,v=int(row['x']),int(row['y'])
            crop=grid[v-2:v+3,u-2:u+3]
            assert crop.shape==(5,5)
            p.append(np.median(crop))
        saved=single(summary,size=size)
        check(np.mean(abs(p-z)),float(saved['MAE_m']))
        check(np.mean(abs(p-z)/z),float(saved['AbsRel']))
    print('原始 384 与 768 数组、5×5 取点和统计一致')
    return z


def optical():
    matching=read(CAL/'pairs.csv')
    train={(s['i'],s['j'],s['id']) for s in matching if int(s['i'])%2}
    val={(s['i'],s['j'],s['id']) for s in matching if not int(s['i'])%2}
    test=read(CAL/'holdout.csv')
    assert {i for a,b,n in train for i in [a,b]}.isdisjoint({i for a,b,n in val for i in [a,b]})
    assert {(s['i'],s['j'],s['id']) for s in test}=={t for t in val if int(t[2])%2}
    for r in read(CAL/'intrinsics.csv'):
        if r['split']=='test':
            q=data(test,r['model'])
            assert len(q)==int(r['n'])
            check(np.quantile(q,[.5,.9]),[float(r['median_px']),float(r['p90_px'])])
            check(np.sqrt(np.mean(q*q)),float(r['rmse_px']))
    print('标定训练帧与留出帧互斥，留出测点数',len(test))


def geometry(z):
    pts=read(CAL/'geometry_points.csv')
    marks=select(read(CAL/'paper_estimates.csv'),method='gate')
    assert [r['point'] for r in marks]==['A1','A2','A3','B1','B2','B3']
    heights=dict(zip([r['point'] for r in marks],data(marks,'height_px')))
    truth=dict(zip(heights,z))
    for r in read(CAL/'geometry_scores.csv'):
        group=select(pts,method=r['method'],protocol=r['protocol'])
        assert len(group)==int(r['n'])
        errors=abs(data(group,'pred_m')-data(group,'true_m'))
        check(errors,data(group,'abs_m'))
        check(errors.mean(),float(r['mae_m']))
        for x in group:
            u,v=x['reference'],x['target']
            check(float(x['true_m']),truth[v])
            if 'anchor' in r['protocol']:
                assert u!=v and u[0]==v[0]
                if r['method']=='gate_height':
                    check(truth[u]*heights[u]/heights[v],float(x['pred_m']))
            if r['protocol']=='other_scene':
                assert u!=v[0]
    for i,row in enumerate(marks):
        xyz=select(read(CAL/'paper_planes.csv'),point=row['point'])
        quad=np.stack([data(xyz,k) for k in 'xyz'],axis=1)
        check(np.linalg.norm(np.roll(quad,1,0)-quad,axis=1),[.297,.210,.297,.210])
        check(quad[:,2].mean(),float(row['pnp_z']))
    print('A4 边长、姿态、轮换参照与所有几何误差一致')
    return data(marks,'pnp_z')


def transfers(z,a4):
    pt=read(CAL/'phone_points.csv')
    for row in read(CAL/'phone_scores.csv'):
        group=select(pt,**{k:row[k] for k in ['lens','h','w','flip','reference','fit']})
        assert len(group)==6
        check(data(group,'truth'),z)
        pred=data(group,'prediction')
        check(np.mean(abs(pred-z)),float(row['mae']))
        raw=data(group,'raw')
        if row['reference']=='raw':
            check(pred,raw)
            continue
        ref=z if row['reference']=='tape' else a4
        for i in (0,3):
            target=slice(i,i+3)
            source=slice(3-i,6-i)
            u,v=raw[source],ref[source]
            if row['fit']=='affine':
                a=((u-u.mean())*(v-v.mean())).sum()/np.sum((u-u.mean())**2)
                b=v.mean()-a*u.mean()
            else:
                a=np.median(v/u)
                b=0.
            check(a*raw[target]+b,pred[target])
            assert all(r['source']!=r['target'][0] for r in group)
    stress=select(read(CAL/'shift_scores.csv'),kernel='linear',reference='A4')
    assert len({(r['dx'],r['dy']) for r in stress})==9
    reference=single(stress,dx=0,dy=0)
    saved=single(read(CAL/'phone_scores.csv'),h=640,w=640,flip=0,lens='original',reference='A4',fit='affine')
    check(float(reference['mae_m']),float(saved['mae']))
    for row in read(CAL/'cloud.csv'):
        with (CAL/('phone_'+row['scene']+'.ply')).open('rb') as fp:
            header=[]
            for _ in range(32):
                line=fp.readline().decode().strip()
                if line=='end_header':
                    break
                header.append(line)
            xyz=np.fromfile(fp,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])['xyz']
        assert len(xyz)==int(row['valid'])==76800-int(row['excluded'])
        assert f'element vertex {len(xyz)}' in header and np.isfinite(xyz).all() and xyz[:,2].min()>0
        check(np.quantile(xyz[:,2],[.05,.5,.95]),[float(row[k]) for k in ('p05','median','p95')])
    print('手机跨场景系数、平移对照和两份点云一致')


def combined(z):
    cams=read(CAL/'joint_cameras.csv')
    limits=read(CAL/'joint_lines.csv')
    for name in ('far','joint','exif'):
        group=select(limits,model=name,holdout=1)
        assert len(group)==490 and all(int(r['idx'])%2 for r in group)
        e=abs(np.r_[data(group,'residual0'),data(group,'residual1')])
        row=single(cams,model=name)
        check(np.quantile(e,[.5,.9]),[float(row['line_p50']),float(row['line_p90'])])
    estim=read(CAL/'joint_estimates.csv')
    scores=read(CAL/'joint_scores.csv')
    pts=read(CAL/'joint_points.csv')
    assert len(estim)==6*len(cams) and len(scores)==5*len(cams)
    raw=select(read(CAL/'shift_raw.csv'),kernel='linear')
    shift=np.stack([data(raw,key) for key in ('p1','p2','p3')],axis=1).reshape(2,9,3)
    for row in cams:
        name=row['model']
        part=select(estim,model=name)
        pose=data(part,'pnp_z').reshape(2,3)
        h=data(part,'height_px').reshape(2,3)
        truth=z.reshape(2,3)
        distance=.297*float(row['f_px'])/h
        check(distance.ravel(),data(part,'height_z'))
        s=np.array([np.polyfit(shift[i,0],pose[i],1) for i in (1,0)])
        pred=shift*s[:,0,None,None]+s[:,1,None,None]
        err=np.abs(pred-truth[:,None,:]).mean(axis=(0,2))
        old_scale=np.median(h*truth,axis=1)[::-1,None]/h
        for key,values in dict(pose=pose,front=distance,network=pred[:,0],scale=old_scale,
                              anchor=truth[:,:1]*h[:,:1]/h[:,1:]).items():
            details=select(pts,method=key,model=name)
            summary=single(scores,method=key,model=name)
            assert len(details)==len(values.ravel())==int(summary['n'])
            ref=truth[:,1:] if key=='anchor' else truth
            check(data(details,'true_m'),ref.ravel())
            check(data(details,'pred_m'),values.ravel())
            check(np.mean(abs(values-ref)),float(summary['mae_m']))
            if key=='network':
                check(np.mean(err),float(summary['shift_mean']))
                check(np.max(err),float(summary['shift_max']))
    print('联合标定、两条玻璃边、A4 尺度与九组平移对照一致')


def edge_stability(z):
    cam=single(read(CAL/'joint_cameras.csv'),model='joint')
    f=float(cam['f_px'])
    scores=read(CAL/'edge_summary.csv')
    points=read(CAL/'edge_points.csv')
    raw=select(read(CAL/'shift_raw.csv'),kernel='linear')
    field=np.stack([data(raw,k) for k in ('p1','p2','p3')],1).reshape(2,9,3)
    with np.load(CAL/'edge_trials.npz',allow_pickle=False) as pack:
        for radius in (0,2,4):
            trials=pack[f'r{radius}']
            assert trials.shape==(1000 if radius else 1,2,6,4)
            for index,name in enumerate(('gradient','color')):
                height=trials[:,index,:,1]
                anchors=height[:,[0,0,3,3]]/height[:,[1,2,4,5]]*z[[0,0,3,3]]
                for key,grid in [('pose',trials[:,index,:,0]),('front',.297*f/height),('anchor',anchors)]:
                    ref=z[[1,2,4,5]] if key=='anchor' else z
                    errors=np.abs(grid-ref).mean(1)
                    row=single(scores,method=name,estimator=key,radius=radius)
                    check([np.median(errors),np.quantile(errors,.95),errors.max()],
                         [float(row[k]) for k in ('p50','p95','maximum')])
                    if radius==0:
                        group=select(points,method=name,estimator=key)
                        check(grid[0],data(group,'pred_m'))
                        check(ref,data(group,'true_m'))
                if radius==0:
                    pose=trials[0,index,:,0].reshape(2,3)
                    ab=np.array([np.polyfit(field[i,0],pose[i],1) for i in [1,0]])
                    grid=field*ab[:,0,None,None]+ab[:,1,None,None]
                    group=select(read(CAL/'edge_network.csv'),method=name)
                    check(np.abs(grid-z.reshape(2,1,3)).mean((0,2)),data(group,'mae_m'))
    print('两档各 1,000 组纸边扰动、均值及分位数一致')


def shift_ensembles(z):
    raw=read(CAL/'offset_raw.csv')
    base={(r['scene'],int(r['dx']),int(r['dy'])):[float(r[k]) for k in ('p1','p2','p3')] for r in raw}
    assert len(base)==162
    detail=read(CAL/'offset_points.csv')
    metrics=read(CAL/'offset_scores.csv')
    assert len(detail)==350 and len(metrics)==14
    for row in metrics:
        method=row['method']
        n=int(row['calls'])
        pts=select(detail,estimate=row['estimate'],method=method)
        approx=select(read(CAL/'edge_points.csv'),method='color',estimator=row['estimate'])
        paper=data(approx,'pred_m').reshape(2,3)
        radius=0 if n==1 else 1 if n<25 else 2
        grid=np.indices((2*radius+1,)*2).reshape(2,-1).T-radius
        if n==5:
            grid=grid[np.abs(grid).sum(1)<=1]
        assert len(grid)==n

        def ensemble(a,b):
            q=np.array([[base[s,a+i,b+j] for i,j in grid] for s in 'AB'])
            if method.startswith('median'):
                return np.median(q,axis=1)
            w=2.**(-np.abs(grid).sum(1)) if method.startswith('gaussian') else None
            return np.average(q,axis=1,weights=w)

        x=ensemble(0,0)
        ab=[np.polyfit(x[i],paper[i],1) for i in (1,0)]
        errors={}
        for r in pts:
            dx,dy=int(r['dx']),int(r['dy'])
            values=ensemble(dx,dy)
            pred=np.hstack([np.polyval(c,y) for y,c in zip(values,ab)])
            check(pred,[float(r[key]) for key in ('A1','A2','A3','B1','B2','B3')])
            errors[dx,dy]=np.mean(abs(pred-z))
            check(errors[dx,dy],float(r['mae_m']))
        assert len(errors)==25
        for rad in [0,1,2]:
            metrics_k=[v for (x,y),v in errors.items() if max(abs(x),abs(y))<=rad]
            count=(2*rad+1)**2
            check(np.mean(metrics_k),float(row['original' if not rad else 'mean'+str(count)]))
            if rad:
                check(max(metrics_k),float(row['max'+str(count)]))
    print('平移融合的 162 组网络原始读数、350 组评分与两个方向的拟合一致')


def depth8():
    measured=read(CAL/'depth8_per_image.csv')
    for row in read(CAL/'depth8_summary.csv'):
        k=single(read(CAL/'depth8_factors.csv'),method=row['method'])
        expected=np.prod([float(k[x]) for x in ('T1','T2','T3','T4')])**.25
        check(expected,float(k['k']))
        group=select(measured,method=row['method'],cal=row['cal'])
        assert len(group)==4 and data(group,'n').sum()==1252894
        check(data(group,'k'),expected if row['cal']=='train' else 1.)
        for key in ('mae','absrel','rmse','delta1','within20'):
            check(data(group,key).mean(),float(row[key]))
    print('Depth8 训练倍率、四图等权汇总和有效像素数一致')


def nyu():
    split=read(NYU/'split.csv')
    train=select(split,partition='train')
    test=select(split,partition='test')
    assert len(train)==795 and len(test)==654
    assert {x['room'] for x in train}.isdisjoint({x['room'] for x in test})
    dev=read(NYU/'development.csv')
    assert {r['idx'] for r in dev}=={r['idx'] for r in train}
    assert {r['room'] for r in select(dev,role='fit')}.isdisjoint({r['room'] for r in select(dev,role='dev')})
    files={'filled':'per_image.csv','raw':'raw_sensor.csv','anchors':'anchor.csv'}
    cfg=json.loads((NYU/'config.json').read_text())
    for model in cfg['modes']:
        for seed in cfg['seeds']:
            with np.load(NYU/f'{model}_{seed}.npz',allow_pickle=False) as weights:
                assert all(np.isfinite(weights[k]).all() for k in weights.files)
    for ref,file in files.items():
        values=read(NYU/file)
        assert {r['idx'] for r in values}=={r['idx'] for r in test}
        for r in select(read(NYU/'metrics.csv'),reference=ref):
            group=select(values,method=r['method'])
            if r['subset']=='disjoint':
                group=select(group,shared=0)
            assert len(group)==len({x['idx'] for x in group})==int(r['images'])
            for k in ('mae','rmse','delta1','absrel','bias','within20'):
                check(data(group,k).mean(),float(r[k]))
    assignment={x['idx']:x['room'] for x in test}
    shared={r['room'] for r in read(NYU/'overlap.csv')}
    assert all((x['shared']=='1')==(x['room'] in shared) for x in split)
    assert all(float(r['correlation'])>.98 for r in read(NYU/'overlap.csv'))
    events=read(NYU/'history.csv')
    refit=read(NYU/'refit.csv')
    for name,count in cfg['epochs'].items():
        history=select(events,model=name)
        assert int(min(history,key=lambda row:float(row['dev_mae']))['epoch'])==count
        for seed in cfg['seeds']:
            assert len(select(refit,model=name,seed=seed))==count
    for ref,file in files.items():
        full=read(NYU/file)
        for r in full:
            assert r['room']==assignment[r['idx']]
            assert (r['shared']=='1')==(r['room'] in shared)
            if ref=='filled':
                assert 0<int(r['n'])<=640*480
        for mode in ('all','disjoint'):
            values=full if mode=='all' else select(full,shared=0)
            baseline='same_mask' if ref=='anchors' else 'square768'
            base={r['idx']:float(r['mae']) for r in select(values,method=baseline)}
            rows=select(read(NYU/'metrics.csv'),reference=ref,subset=mode)
            assert len(rows)==dict(filled=18,raw=5,anchors=4)[ref]
            for row in rows:
                readings=select(values,method=row['method'])
                diff=data(readings,'mae')-np.array([base[r['idx']] for r in readings])
                check(diff.mean(),float(row['diff']))
                assert (diff<0).sum()==int(row['improved'])
                by_room={}
                for r,d in zip(readings,diff):
                    by_room.setdefault(r['room'],[]).append(d)
                group_means=np.array([np.mean(g) for g in by_room.values()])
                check(group_means.mean(),float(row['room_diff']))
                assert len(by_room)==int(row['rooms'])
                assert (group_means<0).sum()==int(row['room_gain'])
    direct=read(NYU/'tradeoff.csv')
    assert len(direct)==4
    for r in direct:
        assert r['method']=='fusion' and r['baseline']=='single'
        a,b=[single(read(NYU/'metrics.csv'),reference=r['reference'],subset=r['subset'],
                    method=n) for n in ('fusion','single')]
        assert a['images']==b['images']==r['images'] and a['rooms']==b['rooms']==r['rooms']
        check(float(r['diff']),float(a['mae'])-float(b['mae']),1e-9)
        check(float(r['room_diff']),float(a['room_diff'])-float(b['room_diff']),1e-9)
    if (NYU/'phone_points.csv').is_file():
        for row in read(NYU/'phone_summary.csv'):
            pts=select(read(NYU/'phone_points.csv'),method=row['method'])
            check(np.mean(abs(data(pts,'true_m')-data(pts,'pred_m'))),float(row['mae']))
            if row['method']=='square768':
                check(data(pts,'pred_m'),data(read(RES/'points.csv'),'768'),2e-4)
    print('NYU 划分、参数、独立房间、有效点与测试汇总一致')


def ground():
    camera=single(read(CAL/'joint_cameras.csv'),model='joint')
    f,k1,k2,cx,cy=[float(camera[key]) for key in ('f_px','k1','k2','cx','cy')]
    variants=('original','dim','bright','jpeg','blur')
    offsets=np.array([0.,-.5,.5,-1.,1.,-2.,2.])
    labels={r['scene']+r['id']:float(r['meters']) for r in read(ROOT/'measurements.csv')}
    boxes=read(CAL/'auto_detections.csv')
    ids={(r['variant'],r['target'][0],r['box']):r['target'] for r in read(CAL/'auto_points.csv')}
    lines=read(CAL/'ground_lines.csv')
    preds=read(CAL/'ground_predictions.csv')
    pts=read(CAL/'ground_points.csv')
    scores=read(CAL/'ground_summary.csv')
    assert len(ids)==30 and len(lines)==10 and len(preds)==len(pts)==420 and len(scores)==70

    def rays(uv):
        # 对半径缩放量用 Newton 法反演径向畸变，复核映射回原始像素的误差。
        xy=(uv-[cx,cy])/f
        t=(xy**2).sum(-1)
        scale=np.ones_like(t)
        for _ in range(5):
            r2=t*scale**2
            scale-=(scale*(1+k1*r2+k2*r2**2)-1)/(1+3*k1*r2+5*k2*r2**2)
        undist=xy*scale[...,None]
        u2=(undist**2).sum(-1,keepdims=True)
        check(f*undist*(1+k1*u2+k2*u2**2)+[cx,cy],uv,1.e-11)
        return np.concatenate([undist,np.ones_like(u2)],axis=-1)

    for variant in variants:
        for mode in ('level','vertical'):
            values={}
            for scene in 'AB':
                rows=select(boxes,variant=variant,scene=scene)
                keys=[r['box'] for r in rows]
                assert len(set(keys))==len(rows)==3
                assert min(float(r[f'y{j}']) for r in rows for j in range(4))>320
                line=single(lines,scene=scene,variant=variant)
                k=np.tan(np.deg2rad(float(line['roll_deg'])))
                check(k,float(line['k']),1.e-11)
                assert int(line['lines'])>=3 and float(line['span'])>=.1
                if mode=='level':
                    k=0.
                feet=np.array([[(float(r[a+'2'])+float(r[a+'3']))/2 for a in 'xy'] for r in rows])
                directions=rays(feet[:,None,:]+np.stack([np.zeros_like(offsets),offsets],axis=1))
                for i,box in enumerate(keys):
                    ref=[j for j in range(3) if j!=i]
                    # 只反投影两张参照纸。水平切向量与两参照点连线的叉积给出平面法向。
                    z=.297*f/data([rows[j] for j in ref],'height_px')
                    p,q=directions[ref,0]*z[:,None]
                    normal=np.cross(q-p,[1.,k,0.])
                    normal/=normal[1]
                    check(normal[0],-k,1.e-11)
                    h=p@normal
                    check(h,q@normal,1.e-11)
                    a=1/(f*h)
                    b=a*(f*normal[2]+k*cx-cy)
                    depth=h/(directions[i]@normal)
                    assert np.isfinite(depth).all() and depth.min()>0
                    target=ids[variant,scene,box]
                    values[target]=depth
                    for dy,d in zip(offsets,depth):
                        r=single(preds,variant=variant,method=mode,scene=scene,box=box,dy=dy)
                        assert {r['ref1'],r['ref2']}==set(keys)-{box}
                        check([float(r[x]) for x in ('x_raw','y_raw','a','b','k','pred_m','shift_m')],
                              [*feet[i],a,b,k,d,d-depth[0]],1.e-7)
                        t=single(pts,variant=variant,method=mode,target=target,box=box,dy=dy)
                        check([float(t[x]) for x in ('pred_m','true_m','abs_m','shift_m')],
                              [d,labels[target],abs(d-labels[target]),d-depth[0]],1.e-7)
            assert set(values)==set(labels) and len(values)==6
            order=sorted(labels)
            depth=np.stack([values[t] for t in order],axis=1)
            errors=abs(depth-[labels[t] for t in order])
            for dy,e,delta in zip(offsets,errors,abs(depth-depth[0])):
                r=single(scores,variant=variant,method=mode,dy=dy)
                assert int(r['n'])==6
                fields=('mae_m','max_m','A_mae_m','B_mae_m','mean_abs_shift_m','max_abs_shift_m')
                check([float(r[x]) for x in fields],
                      [e.mean(),e.max(),e[:3].mean(),e[3:].mean(),delta.mean(),delta.max()],1.e-7)
    print('联合内参反投影、留一脚点、420 条预测和 70 组支承面统计一致')


def filters():
    raw=read(CAL/'filter_raw.csv')
    pred=read(CAL/'filter_pred.csv')
    scores=read(CAL/'filter_scores.csv')
    assert (len(raw),len(pred),len(scores))==(1000,800,16)
    sizes=(576,608,640,672,704)
    bands={'single':(640,),'near3':sizes[1:4],'mean5':sizes,'median5':sizes}
    shifts=[(x,y) for x in range(-2,3) for y in range(-2,3)]
    center=shifts.index((0,0))
    x={(r['scene'],float(r['blur']),int(r['size']),int(r['dx']),int(r['dy'])):
       [float(r[k]) for k in ('p1','p2','p3')] for r in raw}
    y={(r['target'],float(r['blur']),r['method'],int(r['dx']),int(r['dy'])):r for r in pred}
    assert len(x)==len(raw) and len(y)==len(pred) and np.min(list(x.values()))>0
    f=float(single(read(CAL/'joint_cameras.csv'),model='joint')['f_px'])
    boxes=read(CAL/'auto_detections.csv')
    queries=read(ROOT/'measurements.csv')
    assert [r['scene']+r['id'] for r in queries]==['A1','A2','A3','B1','B2','B3']
    refs={}
    for scene in 'AB':
        # 逐点核对源图查询坐标与检测框的唯一包含关系。仿射拟合只用源图纸高。
        rows=select(boxes,scene=scene,variant='original')
        corners=np.array([[[float(r[f'x{i}']),float(r[f'y{i}'])] for i in range(4)] for r in rows])
        edge=np.roll(corners,-1,axis=1)-corners
        xy=np.array([[float(r['x']),float(r['y'])] for r in select(queries,scene=scene)])
        v=xy[:,None,None,:]-corners
        inside=(edge[...,0]*v[...,1]-edge[...,1]*v[...,0]>0).all(-1)
        assert (inside.sum(0)==1).all() and (inside.sum(1)==1).all()
        refs[scene]=inside@(.297*f/data(rows,'height_px'))
    for blur in (0.,.1,.2,.4):
        for method,band in bands.items():
            combine=np.median if method=='median5' else np.mean
            merged={s:combine([[x[s,blur,k,i,j] for k in band] for i,j in shifts],axis=1)
                    for s in 'AB'}
            estimates=[]
            for dst,src in zip('AB','BA'):
                source=merged[src][center]
                centered=source-source.mean()
                a=(centered@refs[src])/(centered@centered)
                b=refs[src].mean()-a*source.mean()
                assert a>0
                z=a*merged[dst]+b
                estimates.append(z)
                for (i,j),p in zip(shifts,z):
                    row=y[dst,blur,method,i,j]
                    assert row['source']==src
                    check([float(row[t]) for t in ('a','b','p1','p2','p3')],[a,b,*p],1.e-9)
            values=np.hstack(estimates)
            assert np.isfinite(values).all() and values.min()>0
            error=abs(values-data(queries,'meters'))
            mae=error.mean(1)
            if blur==0 and method=='single':
                baseline=mae.copy()
            row=single(scores,blur=blur,method=method)
            assert int(row['calls'])==len(band) and int(row['improved'])==sum(mae<baseline)
            fields=('original','mean25','max25','drift','min_depth','A','B')
            check([float(row[t]) for t in fields],[mae[center],mae.mean(),mae.max(),
                  values.std(0).mean(),values.min(),error[:,:3].mean(),error[:,3:].mean()],1.e-9)
    print('预滤波 1,000 组原始读数、800 组双向定标预测和 16 项汇总一致')


def photometric():
    """逐点复算两种固定配置的对侧仿射系数，核对五种成像条件。"""
    values=read(CAL/'photometric.csv')
    labels={x['scene']+x['id']:x for x in read(ROOT/'measurements.csv')}
    refs={r['target']:float(r['front_m']) for r in read(CAL/'auto_points.csv')
          if r['variant']=='original'}
    saved={(r['method'],r['target'],float(r['blur'])):r for r in read(CAL/'filter_pred.csv')
           if int(r['dx'])==int(r['dy'])==0}
    measured={(r['method'],r['variant'],r['target']):r for r in values}
    variants=('original','dim','bright','jpeg','blur')
    sizes=(576,608,640,672,704)
    assert len(measured)==len(values)==60 and len(labels)==len(refs)==6
    for method,blur,scales in [('single',0.,(640,)),('median5',.1,sizes)]:
        for src,dst in [('A','B'),('B','A')]:
            keys=[src+str(j) for j in (1,2,3)]
            x=np.array([float(measured[method,'original',key]['raw_m']) for key in keys])
            y=np.array([refs[key] for key in keys])
            a=np.dot(x-x.mean(),y-y.mean())/np.sum((x-x.mean())**2)
            b=y.mean()-a*x.mean()
            assert a>0
            old=saved[method,dst,blur]
            assert old['source']==src
            for variant in variants:
                for j in (1,2,3):
                    key=dst+str(j)
                    r=measured[method,variant,key]
                    lab=labels[key]
                    assert r['source']==src and r['x']==lab['x'] and r['y']==lab['y']
                    assert float(r['blur'])==blur and int(r['calls'])==len(scales)
                    assert all(bool(r[f'raw{s}_m'])==(s in scales) for s in sizes)
                    raw=np.array([float(r[f'raw{s}_m']) for s in scales])
                    assert np.isfinite(raw).all() and raw.min()>0
                    p=np.median(raw)
                    pred=a*p+b
                    z=float(lab['meters'])
                    assert np.isfinite(pred) and pred>0
                    np.testing.assert_allclose(
                        [float(r[v]) for v in ('raw_m','a','b','pred_m','true_m','abs_m')],
                        [p,a,b,pred,z,abs(pred-z)],rtol=0,atol=1e-8)
                    if variant=='original':
                        assert abs(pred-float(old['p'+str(j)]))<=1e-4
    print('两种固定配置、另一幅原图定标、四种扰动与原图共 60 个预测均一致')


if __name__=='__main__':
    truth=basic()
    optical()
    automatic()
    ground()
    filters()
    photometric()
    targets=geometry(truth)
    transfers(truth,targets)
    combined(truth)
    edge_stability(truth)
    shift_ensembles(truth)
    depth8()
    if (NYU/'metrics.csv').exists():
        nyu()
