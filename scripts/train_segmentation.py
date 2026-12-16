#!/usr/bin/env python3
"""Train YOLO11s-seg and YOLO26s-seg using the documented paired protocol."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.dataset import prepare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"runs/training")
    p.add_argument("--device",default="0")
    p.add_argument("--model",choices=["yolo11","yolo26","both"],default="both")
    a=p.parse_args(); out=a.output.resolve()
    if out.exists(): p.error("Choose a new output directory; existing runs are not overwritten.")
    out.mkdir(parents=True)
    prepare(ROOT/"data/annotated",out/"dataset")
    recipe=json.loads((ROOT/"configs/training_recipe.json").read_text())
    from ultralytics import YOLO
    selected=["YOLO11s-seg","YOLO26s-seg"] if a.model=="both" else (["YOLO11s-seg"] if a.model=="yolo11" else ["YOLO26s-seg"])
    init={"YOLO11s-seg":"yolo11s-seg.pt","YOLO26s-seg":"yolo26s-seg.pt"}
    for name in selected:
        model=YOLO(init[name])
        model.train(data=str(out/"dataset/dataset.yaml"),imgsz=recipe["imgsz"],optimizer=recipe["optimizer"],lr0=recipe["lr0"],epochs=recipe["epochs"],patience=recipe["patience"],seed=recipe["seed"],deterministic=recipe["deterministic"],fliplr=recipe["fliplr"],flipud=recipe["flipud"],degrees=recipe["degrees"],scale=recipe["scale"],hsv_h=recipe["hsv_h"],hsv_s=recipe["hsv_s"],hsv_v=recipe["hsv_v"],mosaic=recipe["mosaic"],mixup=recipe["mixup"],copy_paste=recipe["copy_paste"],batch=recipe["batch"],device=a.device,project=str(out),name=name,exist_ok=False)

if __name__=="__main__": main()
