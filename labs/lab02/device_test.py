"""[INPUT] 保存的 NYU 校准参数、课程原图与手机测点。
[OUTPUT] 固定校准器迁移至手机的六点误差，不使用 A4 或局部标尺。
[POS] 拟合结束后单独运行。复用课堂预处理并核对原始 768 输出。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import numpy as np
from PIL import Image, ImageOps
from selfcal import ROOT, write
from paper import records
from multiscene import create_model, metrics
from nyu_eval import NYU, features, summarized
from calibrator import unpack_file, fix, SEED
from score_nyu import corrected, models


def estimate(files):
    nets=models()
    model=create_model()
    outputs=[]
    for scene,path in zip('AB',files):
        with Image.open(path) as photo:
            img=ImageOps.exif_transpose(photo).convert('RGB')
        img.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        im=np.ascontiguousarray(np.array(img)[:,:,::-1])
        p,aux=features(model,im)
        np.testing.assert_allclose(p[0],np.load(ROOT/'results'/f'{scene}_768.npy'),
                                   rtol=2e-4,atol=1e-4)
        maps=corrected(nets,unpack_file(summarized(p,im,aux)),p)
        outputs.append(dict(square768=p[0],**maps))
    return outputs


def main():
    fix(SEED)
    outputs=estimate(sorted((ROOT/'photos').glob('*.jpg'))[:2])
    names,points,_=records()
    z=np.array([float(r['meters']) for r in points])
    result=[];summary=[]
    for mode in outputs[0]:
        predictions=[]
        for i,point in enumerate(points):
            grid=outputs[i//3][mode]
            x,y=int(point['x']),int(point['y'])
            pred=float(np.median(grid[y-2:y+3,x-2:x+3]))
            predictions.append(pred)
            result.append(dict(method=mode,target=names[i],pred_m=pred,true_m=z[i],abs_m=abs(pred-z[i])))
        summary.append(dict(method=mode,n=len(z),**metrics(z,predictions)))
        print(mode,'手机六点 MAE（米）',round(summary[-1]['mae'],4))
    write(NYU/'phone_points.csv',result)
    write(NYU/'phone_summary.csv',summary)


if __name__=='__main__':
    main()
