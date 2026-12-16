#!/usr/bin/env python3
"""Run FP-MAFT on a centered 20-second clip using the included YOLO26 checkpoint."""
import argparse, importlib.metadata, json, subprocess, sys, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.integrity import sha256,check_weight

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",type=Path,required=True)
    p.add_argument("--session",required=True)
    p.add_argument("--weights",type=Path,default=ROOT/"models/yolo26s-seg-paired.pt")
    p.add_argument("--sam2-checkpoint",type=Path,required=True)
    p.add_argument("--sam2-config",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--previews",action="store_true")
    a=p.parse_args()
    for f in [a.video,a.sam2_checkpoint]:
        if not f.is_file(): p.error(f"Missing file: {f}")
    weight_hash=check_weight(ROOT,a.weights,"YOLO26s-seg-paired")
    out=a.output.resolve()
    if out.exists(): p.error("Output must be a new directory.")
    if a.check_only:
        print(json.dumps({"status":"PASS","video_sha256":sha256(a.video),"weights_sha256":weight_hash,"sam2_sha256":sha256(a.sam2_checkpoint)},indent=2)); return
    try:
        import cv2, numpy as np, torch
        from ultralytics import YOLO
        from sam2.build_sam import build_sam2_video_predictor
        from simofish_repro import fpmaft as core
    except ImportError as exc:
        p.error(f"Inference environment is incomplete: {exc}. See docs/INFERENCE.md.")
    if not torch.cuda.is_available(): p.error("FP-MAFT temporal-memory inference requires a CUDA GPU.")
    meta=core.probe_video(a.video); duration=20.0
    if not np.isfinite(meta["duration_s"]) or meta["duration_s"]<duration: p.error("Video must contain a complete 20-second clip.")
    start=(meta["duration_s"]-duration)/2
    out.mkdir(parents=True); frames=out/"frames"; frames.mkdir()
    subprocess.run(["ffmpeg","-y","-ss",f"{start:.6f}","-i",str(a.video.resolve()),"-t",f"{duration:.6f}","-an","-q:v","2","-start_number","0",str(frames/"%06d.jpg")],check=True)
    paths=sorted(frames.glob("*.jpg"))
    if len(paths)<3: raise RuntimeError("Insufficient decoded frames")
    image=cv2.imread(str(paths[0])); fps=len(paths)/duration
    clip=dict(clip_id="TEST_"+a.session+"_C1",session=a.session,clip_root=out,frames_dir=frames,frame_paths=paths,n_frames=len(paths),fps=fps,width=image.shape[1],height=image.shape[0])
    cfg=core.default_cfg(); cfg["max_lost"]=10**9
    protocol=json.loads((ROOT/"configs/test_protocol.json").read_text())
    run_protocol=dict(protocol=protocol,video_sha256=sha256(a.video),weights_sha256=weight_hash,sam2_sha256=sha256(a.sam2_checkpoint),sam2_config=a.sam2_config,start_s=start,duration_s=duration,decoded_frames=len(paths),fps=fps,cfg=cfg)
    run_hash=hashlib.sha256(json.dumps(run_protocol,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    versions={}
    for package in ["torch","ultralytics","numpy","pandas","scipy","opencv-python","SAM-2"]:
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]="not reported"
    (out/"run_manifest.json").write_text(json.dumps({**run_protocol,"run_sha256":run_hash,"versions":versions},indent=2)+"\n")
    model=YOLO(str(a.weights.resolve())); raw_cache=[]
    for i,path in enumerate(paths):
        result=model.predict(cv2.imread(str(path)),imgsz=cfg["imgsz"],conf=cfg["infer_conf"],iou=cfg["nms_iou"],max_det=cfg["max_det"],classes=[0],device=0,verbose=False)[0]
        raw=[]
        if result.boxes is not None and result.masks is not None:
            boxes=result.boxes.xyxy.detach().cpu().numpy(); confs=result.boxes.conf.detach().cpu().numpy()
            for j,(box,conf,polygon) in enumerate(zip(boxes,confs,result.masks.xy)):
                pts=np.asarray(polygon,dtype=np.float32)
                if len(pts)>=3: raw.append(dict(det_index=j,bbox=tuple(map(float,box)),confidence=float(conf),polygon=pts))
        raw_cache.append(raw)
        if i%100==0: print(f"Detector frame {i}/{len(paths)}",flush=True)
    del model; torch.cuda.empty_cache()
    core.CFG=cfg; core.DEVICE="cuda"; core.METHOD_NAME="FP-MAFT"; core.N_FISH=30
    core.BURN_IN_SECONDS=2.0; core.BURN_IN_MAX_GAP_SECONDS=.25; core.OUTPUT_ROOT=out/"tracking"
    core.PROTOCOL_SHA256=run_hash; core.RESUME=False; core.SAVE_PREVIEWS=a.previews; core.clip=clip
    core.AMP_DTYPE=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
    core.sam2_model=build_sam2_video_predictor(a.sam2_config,str(a.sam2_checkpoint.resolve()),device="cuda",apply_postprocessing=True)
    summary=core.run_fp_maft(clip,"YOLO26s-seg-paired",raw_cache)
    print(json.dumps(summary,indent=2,default=str))

if __name__=="__main__": main()
