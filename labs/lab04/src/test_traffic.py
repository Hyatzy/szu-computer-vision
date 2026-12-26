"""[INPUT] 人工构造的短轨迹、缺失记录和顺序到达的候选位置。
[OUTPUT] 顺序求和、越线计数、错跟、遮挡窗口和课堂切换条件的边界检查。
[POS] 与外部视频和模型无关。直接运行即可测试评分与切换代码。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import unittest
from course_gate import Selector
from traffic_conditions import visible_events
from traffic_metrics import cycle, first_cross, matches, examine, cross_summary


def sample(i, y=245, pred=245, *, score=1, rival=0, overlap=0, seed=0):
    return dict(frame=i, seed=seed, gy=y-10, gv=y+10,
                py=pred-10 if pred else 0, pv=pred+10 if pred else 0,
                iou=score, rival_iou=rival, overlap=overlap)


def score_track(rows):
    episodes = []
    result = examine(rows, 'held', 'U20', 'example', 5, [], episodes)
    return result, episodes


class TrafficTest(unittest.TestCase):
    def test_ordered_total(self):
        values = [0.1] * 10
        entry, _ = score_track([sample(0, seed=1)]+[
            sample(i, score=v) for i, v in enumerate(values, 1)])
        self.assertEqual(entry['total_iou'], 0.9999999999999999)
        self.assertEqual(entry['early_sum'], entry['total_iou'])

    def test_line_tolerance(self):
        for truth, report, limit, counts in [
            (40,43,3,(1,0,0)), (40,37,3,(1,0,0)), (40,44,3,(0,1,1)),
            (40,41,0,(0,1,1)), (40,None,3,(0,0,1)), (None,30,3,(0,1,0)),
            (None,None,3,(0,0,0)), (0,0,0,(1,0,0))
        ]:
            self.assertEqual(matches(truth,report,limit),counts)

    def test_no_crossings(self):
        cases = [dict(line_eligible=1,gt=None,alarm=None),
                 dict(line_eligible=0,gt=1,alarm=1)]
        result = cross_summary(cases,3)
        self.assertEqual(result['checked'],1)
        self.assertIsNone(result['f1'])

    def test_up_and_down(self):
        self.assertEqual(first_cross([sample(3,266),sample(4,274)]),(0,None,None))
        self.assertEqual(first_cross([sample(3,265),sample(4,270,270)]),(1,4,4))
        rows = [sample(3,275,240),sample(4,271,None),sample(6,266,273),sample(7,270,270)]
        self.assertEqual(first_cross(rows),(1,6,7))

    def test_lost_and_seed(self):
        rows = [sample(3,seed=1),sample(4,score=.5),sample(8,275,None,score=0)]
        result, episodes = score_track(rows)
        self.assertEqual(result['n'],2)
        self.assertEqual(result['iou'],.25)
        self.assertEqual(result['missing'],1)
        self.assertEqual(result['gt'],8)
        self.assertIsNone(result['alarm'])
        self.assertEqual(episodes[0]['duration'],3)
        self.assertEqual(episodes[0]['complete5'],0)

    def test_identity_breaks_on_time_gap_or_tie(self):
        rows = [sample(0,seed=1)] + [sample(i,score=.3,rival=.9) for i in [1,2,5,6]]
        rows += [sample(7,score=.7,rival=.7),sample(8,score=.2,rival=.5)]
        item,_ = score_track(rows)
        self.assertEqual((item['wrong'],item['sustained'],item['max_wrong']),(4,0,2))
        rows += [sample(i,score=.3,rival=.51) for i in [9,10,11]]
        item,_ = score_track(rows)
        self.assertEqual((item['wrong'],item['sustained'],item['max_wrong']),(7,1,3))

    def test_overlap_ends_at_next_annotated_frame(self):
        rows = [sample(i,overlap=.25) for i in [0,1,2]] + [sample(3,overlap=.24)]
        self.assertEqual(list(cycle(rows)),[(3,'overlap',3)])
        rows = [sample(i,overlap=.6) for i in [0,1,2,4,5]] + [sample(6)]
        self.assertEqual(list(cycle(rows)),[(3,'gap',1)])

    def test_missing_frame_shortens_window(self):
        rows = [sample(0,seed=1),sample(3,score=.1),sample(4,score=.2),sample(8,score=.9)]
        _, events = score_track(rows)
        self.assertEqual((events[0]['within5_ok'],events[0]['complete5']),(0,0))
        self.assertEqual(events[1]['first_ok'],1)

    def test_actual_occlusion(self):
        blocked = [(i,g,0) for i,g in enumerate(('1','2','2'))]
        clear = [(i+3,'0',s) for i,s in enumerate((.2,.4,.1,.49,.5))]
        self.assertEqual(list(visible_events(blocked+clear)),[(3,3,0,1,1,.2)])
        self.assertEqual(list(visible_events(blocked+clear[1:])),[])
        self.assertEqual(list(visible_events(blocked+[(3,'3',.7)]+clear[1:])),[])

    def test_selector_reads_only_current_inputs(self):
        gate = Selector()
        def step(i, reliable):
            p = dict(cx=100+i*5,cy=200,area=10000)
            q = dict(cx=p['cx']+(0 if reliable else 15),cy=200,
                     action='detect' if reliable else 'coast')
            return gate.step(p,q)
        for i in range(11):
            self.assertEqual(step(i,i<10),'identity')
        self.assertEqual(step(11,False),'perspective')
        self.assertEqual([step(i,True) for i in range(12,15)],
                         ['perspective','perspective','identity'])


if __name__ == '__main__':
    unittest.main()
