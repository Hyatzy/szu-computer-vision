"""[INPUT]: run_experiment.py 的逐帧分割、光流和实验视频。
[OUTPUT]: outputs/recheck 的逐帧原始记录、漂移标记、重复耗时和状态一致性。
[POS]: 复测不改变原轨迹。门限只适用于本片段中持续接近镜头的车辆。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv
import statistics
from math import hypot
import run_experiment as base

OUT = base.OUT_DIR / "recheck"
OUT.mkdir(exist_ok=True)

def flag_track(records):
    """逐帧检查，出现异常后拒绝继续以该轨迹判定越线。"""
    peak = 0
    reason = ""
    for i, r in enumerate(records):
        if r["state"] == "丢失":
            reason = reason or "原判定丢失"
        if i and not reason:
            if r["area"] > 2.5 * records[i-1]["area"]:
                reason = "面积突增"
            elif r["area"] < 0.60 * peak:
                reason = "面积回落"
            elif i >= 3 and r["cy"] - records[i-3]["cy"] < 3:
                reason = "纵向运动停滞"
        peak = max(peak,r["area"])
        yield dict(clip_frame=r["frame_id"],source_frame=r["frame_id"]+110,
                   cy=r["cy"],area=r["area"],raw=r["state"],checked="丢失" if reason else r["state"],
                   reason=reason,ms=r["total_ms"])

def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def main():
    base.torch.set_num_threads(4)
    predictor=base.build_predictor(device="cpu")
    frames,fps,total=base.load_sampled_frames(base.VIDEO_PATH,base.STRIDE)
    assert fps==25 and total==141 and len(frames)==29
    base.run_box_tracking(predictor,frames[:3])
    base.run_optical_flow_hybrid(predictor,frames[:3])
    summary=[]
    methods=["0.25","flow","0.00","0.05","0.60"]
    for i in range(3):
        order=[methods,methods[::-1],methods[2:]+methods[:2]][i]
        paired={}
        for key in order:
            res=(base.run_optical_flow_hybrid(predictor,frames) if key=="flow"
                 else base.run_box_tracking(predictor,frames,float(key)))
            raw=res["records"]
            rows=list(flag_track(raw))
            write(f"{key}_{i+1}.csv",rows)
            loss=next((r for r in rows if r["reason"]),None)
            first=next((r["clip_frame"] for r in rows if r["checked"]=="越线后"),None)
            summary.append(dict(trial=i+1,method=key,mean_ms=res["avg_total_ms"],
                                raw_loss=sum(r["raw"]=="丢失" for r in rows),
                                first_flag=loss["clip_frame"] if loss else "",reason=loss["reason"] if loss else "",
                                first_cross=first,checked_loss=sum(r["checked"]=="丢失" for r in rows)))
            if key in ("0.25","flow"):
                paired[key]=raw
            print(summary[-1],flush=True)
            write("summary.csv",summary)
            del res
        pairs=list(zip(paired["0.25"],paired["flow"]))
        print("state matches",sum(a["state"]==b["state"] for a,b in pairs),
              "RMSE",statistics.mean(hypot(a["cx"]-b["cx"],a["cy"]-b["cy"])**2 for a,b in pairs)**0.5,flush=True)
    for key in methods:
        print(key,statistics.median(r["mean_ms"] for r in summary if r["method"]==key))

if __name__=="__main__":
    main()
