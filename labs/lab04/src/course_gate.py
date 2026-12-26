"""[INPUT] 课堂视频中两个分支从首帧到当前帧的估计轨迹。评分时再读近似轮廓分数。
[OUTPUT] 按帧选择的分支、评分位置、首次越线帧与八帧平均值。
[POS] 单独探索课内连续遮挡，独立于已冻结的两套真实视频评测。仅用标准库。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import math
import statistics
import tempfile
from pathlib import Path
from collections import defaultdict
from traffic_metrics import read, save

BASE = Path(__file__).resolve().parents[1]/'outputs/real/course'
OLD, NEW = 'perspective','identity'


class Selector:
    """不读真实遮挡时刻、检测答案、线位置或参考轮廓。"""
    def __init__(self):
        self.trail = []
        self.unsupported = self.matches = 0
        self.active = False

    def step(self,left,right):
        if not left['cx']:
            self.trail.clear()
            self.active = False
            return NEW
        point = float(left['cx']),float(left['cy'])
        self.trail = (self.trail+[point])[-12:]
        if not right['cx']:
            return OLD
        span = math.sqrt(float(left['area']))
        target = float(right['cx']),float(right['cy'])
        error = math.dist(point,target)/max(1,span)
        # detect 只表示检测框通过了位置与大小检查；其余动作不提供该确认。
        fresh = right['action']=='detect'
        self.unsupported = 0 if fresh else self.unsupported+1
        length = sum(math.dist(a,b) for a,b in zip(self.trail,self.trail[1:]))
        steady = (len(self.trail)==12 and length>.15*span and
                  math.dist(point,self.trail[0])>=.86*length)
        if not self.active and steady and self.unsupported>=2:
            self.active = error>.065 or right['action']=='coast'
        self.matches = self.matches+1 if fresh and error<.10 else 0
        if self.matches>=3:
            self.active = False
        return OLD if self.active else NEW


def select(folder,dest):
    tracks = defaultdict(lambda:defaultdict(dict))
    for row in read(folder/'positions.csv'):
        tracks[row['test']][int(row['source'])][row['method']] = row
    picks = []
    for case,frames in tracks.items():
        selector = Selector()
        assert sorted(frames)==list(range(110,251))
        for i in sorted(frames):
            current = frames[i]
            branch = selector.step(current[OLD],current[NEW])
            r = current[branch]
            picks.append(dict(test=case,source=i,branch=branch,cx=r['cx'],cy=r['cy'],area=r['area']))
    save(dest/'gate_positions.csv',picks)
    # 到这里才访问参考轮廓得分。评分记录不参与切换判断。
    scores = {(r['test'],int(r['source']),r['method']):float(r['iou']) for r in read(folder/'iou.csv')}
    old_results = {(r['test'],r['method']):r for r in read(folder/'summary.csv')}
    output = []
    for case in tracks:
        part = [x for x in picks if x['test']==case]
        sampled = [scores[case,r['source'],r['branch']] for r in part if (case,r['source'],r['branch']) in scores]
        assert len(sampled)==8
        first = next((r['source'] for r in part if r['cy'] and float(r['cy'])>=400),None)
        left,right = (old_results[case,m] for m in (OLD,NEW))
        output.append(dict(test=case,perspective=left['iou'],identity=right['iou'],gate=statistics.mean(sampled),
                           perspective_first=left['first'],identity_first=right['first'],gate_first=first,
                           perspective_frames=sum(x['branch']==OLD for x in part),
                           combined_calls=int(left['calls'])+int(right['calls'])))
    save(dest/'gate_summary.csv',output)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=BASE)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if not args.check:
        select(args.folder,args.folder)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            select(args.folder,Path(tmp))
            for f in Path(tmp).iterdir():
                assert f.read_bytes()==(args.folder/f.name).read_bytes()
        print('切换轨迹与评分一致。')
