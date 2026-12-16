#!/usr/bin/env python3
"""Evaluate the included YOLO segmentation checkpoints on the held-out TEST split."""
import argparse, csv, json, platform, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.integrity import check_weight,sha256
from simofish_repro.dataset import audit,prepare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="0")
    p.add_argument("--output",type=Path,default=ROOT/"runs/segmentation_evaluation")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args(); out=a.output.resolve()
    if out.exists(): p.error("Choose a new output directory; existing runs are not overwritten.")
    models={
        "YOLO11s-seg-paired":ROOT/"models/yolo11s-seg-paired.pt",
        "YOLO26s-seg-paired":ROOT/"models/yolo26s-seg-paired.pt",
    }
    hashes={k:check_weight(ROOT,v,k) for k,v in models.items()}
    rows,counts=audit(ROOT/"data/annotated")
    test=[r for r in rows if r["split"]=="test"]
    if len(test)!=72 or sum(r["instances"] for r in test)!=1612:
        raise ValueError("Held-out TEST split differs from the recorded protocol")
    if a.check_only:
        print(json.dumps({"status":"PASS","test_images":len(test),"test_instances":sum(r["instances"] for r in test),"weights_sha256":hashes},indent=2)); return
    import torch, ultralytics
    from ultralytics import YOLO
    out.mkdir(parents=True)
    prepare(ROOT/"data/annotated",out/"dataset")
    manifest={"python":platform.python_version(),"ultralytics":ultralytics.__version__,"torch":torch.__version__,"cuda":torch.version.cuda,"device":a.device,"weights_sha256":hashes}
    results=[]
    for name,path in models.items():
        model=YOLO(str(path))
        m=model.val(data=str(out/"dataset/dataset.yaml"),split="test",imgsz=640,batch=1,device=a.device,workers=2,plots=True,project=str(out/"evaluation"),name=name,exist_ok=True,verbose=False)
        row={"model":name,"weights_sha256":hashes[name],"params":sum(t.numel() for t in model.model.parameters())}
        for prefix,obj in [("box",m.box),("mask",m.seg)]:
            row[prefix+"_precision"]=float(obj.mp); row[prefix+"_recall"]=float(obj.mr); row[prefix+"_mAP50"]=float(obj.map50); row[prefix+"_mAP50_95"]=float(obj.map)
        row["inference_ms_per_image"]=float(m.speed["inference"]); row["inference_fps"]=1000.0/row["inference_ms_per_image"]
        results.append(row)
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    with (out/"segmentation_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    manifest["output_sha256"]=sha256(out/"segmentation_metrics.csv")
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Completed:",out)

if __name__=="__main__": main()
