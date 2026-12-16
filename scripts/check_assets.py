#!/usr/bin/env python3
"""Check the data split, included checkpoint hashes and external inference requirements."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.dataset import audit
from simofish_repro.integrity import check_weight

rows,counts=audit(ROOT/"data/annotated")
models={
 "YOLO11s-seg-paired":ROOT/"models/yolo11s-seg-paired.pt",
 "YOLO11s-seg-comparator":ROOT/"models/yolo11s-seg-comparator.pt",
 "YOLO26s-seg-paired":ROOT/"models/yolo26s-seg-paired.pt",
}
hashes={k:check_weight(ROOT,v,k) for k,v in models.items()}
print(json.dumps({"status":"PASS","dataset_counts":counts,"weights_sha256":hashes,"external":json.loads((ROOT/"configs/external_assets.json").read_text())["fpmaft_external_dependency"]},indent=2))
