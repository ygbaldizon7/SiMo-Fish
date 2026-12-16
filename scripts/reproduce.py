#!/usr/bin/env python3
"""Recompute the reported numerical summaries from the retained experimental outputs."""
import argparse
import json
import shutil
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.integrity import verify
from simofish_repro.replay import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"runs/reproduction")
    p.add_argument("--skip-checksums",action="store_true")
    a=p.parse_args()
    out=a.output.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    report={"integrity":None,"replay":None}
    if not a.skip_checksums:
        report["integrity"]=verify(ROOT)
    report["replay"]=run(ROOT,out)
    (out/"run_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":"PASS","output":str(out)},indent=2))

if __name__=="__main__":
    main()
