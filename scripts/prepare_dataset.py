#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from simofish_repro.dataset import prepare

def main():
    p=argparse.ArgumentParser(description='Copy the audited session split without changing source images or labels.')
    p.add_argument('--source',type=Path,default=ROOT/'data/annotated')
    p.add_argument('--output',type=Path,default=ROOT/'runs/dataset')
    a=p.parse_args()
    try: print(prepare(a.source,a.output))
    except (ValueError,OSError) as exc:p.exit(1,str(exc)+'\n')
if __name__=='__main__':main()
