"""[INPUT] 人工构造的空帧、检测框、掩膜与越线事件，不读取评测集。
[OUTPUT] 自动建轨、身份关联、边缘条件和评分回归测试。
[POS] 固定验证程序边界，避免漏检、重复报警和遮挡被误计。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import unittest
import numpy as np
from auto_check import identity
from auto_fuse import fuse
from auto_predict import FIXED
from auto_memory import Parked
from auto_score import assign,evaluate,events,line_score,recovery
from auto_segment import pack,unpack,resolve
from auto_track import Tracker
from auto_video import Crossing,centroid

ZERO=np.empty((0,4),np.int16)


def box(x=0,c=.91,kind=2):
    return [x,10,x+20,30,c,kind]


def ref(k,x=0):
    return [k,x,10,x+20,30,-1]


def gt(frames,areas=()):
    return dict(seq='U01',labels=frames,ignore=areas,image_size=(80,60))


class State(unittest.TestCase):
    def setUp(self):
        self.tr=Tracker(FIXED)

    def run_frame(self,*rows):
        return [x[0] for x in self.tr.step(list(rows),ZERO)]

    def test_empty_and_new(self):
        self.assertEqual(self.run_frame(),[])
        self.assertEqual(self.run_frame(box()),[1])
        self.assertEqual(self.run_frame(box(40),box(1)),[1,2])
        self.assertEqual(self.run_frame(box(39)),[2])

    def test_weak(self):
        self.assertEqual(self.run_frame(box(0,.2)),[])
        self.assertEqual(self.run_frame(box(0,.36)),[])
        self.assertEqual(self.run_frame(box(1,.21)),[1])
        self.assertEqual(self.run_frame(box(2,.1)),[])

    def test_disappearance(self):
        self.assertEqual(self.run_frame(box()),[1])
        for _ in range(9):
            self.assertEqual(self.run_frame(),[])
        self.assertEqual(self.run_frame(box()),[1])
        for _ in range(10):
            self.assertEqual(self.run_frame(),[])
        self.assertEqual(self.run_frame(box()),[2])

    def test_duplicate_and_group(self):
        self.assertEqual(len(fuse([box(),box(1)],[box()])),1)
        self.assertEqual(len(fuse([box()],[box(0,kind=3)])),2)
        self.assertEqual(fuse([box(0,.8)],[])[0][4],.448)
        self.assertEqual(fuse([],[]),[])

    def test_stationary_recovery(self):
        memory=Parked()
        base=[2,*box(0)]
        for _ in range(6):
            self.assertEqual(memory.step([base])[0][0],1)
        self.assertEqual(memory.step([]),[])
        linked=memory.step([[3,*box(2)]])
        self.assertEqual(linked[0],[1,*box(2)])
        old=memory.step([[2,*box(35)],[3,*box(2)]])
        self.assertEqual([r[0] for r in old],[2,1])
        for _ in range(30):
            memory.step([])
        self.assertNotEqual(memory.step([[4,*box(2)]])[0][0],1)

    def test_moving_not_joined(self):
        memory=Parked()
        for j in range(8):
            memory.step([[5,*box(4*j)]])
        self.assertNotEqual(memory.step([[6,*box(16)]])[0][0],1)

    def test_no_future_boxes(self):
        a=[self.tr.step([box(i)],ZERO) for i in range(4)]
        b=repr(a)
        for i in range(3):
            self.tr.step([],ZERO)
        self.assertEqual(repr(a),b)


class Scoring(unittest.TestCase):
    def test_match_cardinality(self):
        m=np.array([[1.,.53],[.52,.49]])
        self.assertEqual(set(assign(m,m>=.5)),{(0,1),(1,0)})
        self.assertEqual(identity({(1,1):6,(1,2):4,(2,1):5}),9)

    def test_switch_after_gap(self):
        count,_=evaluate(gt([[ref(1)]]*3),[[[1,*box()]],[],[[2,*box()]]])
        self.assertEqual((count['idtp'],count['ids'],count['fn'],count['across80']),(1,1,1,0))

    def test_no_labels(self):
        c,_=evaluate(gt([[]]),[[[1,*box()]]])
        self.assertEqual((c['tp'],c['fp'],c['objects']),(0,1,0))

    def test_ignore(self):
        mask=[[0,0,25,40]]
        rows=[[[9,*box()],[8,*box(2)],[6,*box(40)]]]
        c,_=evaluate(gt([[ref(7)]],mask),rows)
        self.assertEqual((c['tp'],c['fp'],c['ignored']),(1,2,0))
        c,_=evaluate(gt([[]],[[0,0,10,40]]),[[[1,*box()]]])
        self.assertEqual(c['ignored'],0)
        c,_=evaluate(gt([[]],mask),[[[1,*box()]]])
        self.assertEqual(c['ignored'],1)

    def test_direction_and_delay(self):
        a=[[1,10,1,0,6]]
        b=[[2,10,-1,0,6],[8,14,1,0,6],[3,12,1,10,16],[5,13,1,2,8]]
        self.assertEqual(line_score(a,b),[(0,3)])
        self.assertFalse(line_score(a,b,2))

    def test_crossing(self):
        step=Crossing(20)
        heights=[20,None,19,19,20,21,19]
        frames=[]
        for t,y in enumerate(heights):
            step.update(t,25,1,10,y)
            frames.append([[1,0,y-1,20,y+1]] if y is not None else [])
        self.assertEqual([x['frame'] for x in step.alarms],[4])
        self.assertEqual(list(events(frames,20)),[[1,4,1,0,20]])

    def test_occlusion(self):
        seq=list(enumerate([0,2,2,1,0]))
        self.assertEqual(list(recovery(seq,{0:2,4:2})),[[4,3,1,0,1]])
        self.assertEqual(list(recovery(seq,{0:2})),[[4,3,0,0,0]])
        self.assertEqual(list(recovery(seq,{0:2,4:8})),[[4,3,1,0,0]])
        self.assertFalse(list(recovery(seq[:2]+seq[3:],{0:2,4:2})))

    def test_binary_mask(self):
        m=np.zeros((5,11),np.uint8)
        m[1:4,2:9]=1
        value=unpack(pack(5,(40,10,m)))
        self.assertEqual(centroid(value),(45,12,21))
        self.assertEqual(centroid(unpack(pack(5,(1,0,m*0)))),(None,None,0))
        one,two=resolve([(0,0,m*1.),(0,0,m*2.)],[[1,*box()],[2,*box()]],m.shape)
        self.assertEqual((one[2].sum(),two[2].sum()),(0,21))


if __name__=='__main__':
    unittest.main(verbosity=2)
