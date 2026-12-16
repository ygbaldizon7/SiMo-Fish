"""Repository and model integrity checks."""
import hashlib
import json
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def verify(root):
    root=Path(root)
    manifest=json.loads((root/"checksums.json").read_text())
    failed=[]
    for name,expected in manifest["files"].items():
        p=root/name
        if not p.is_file() or sha256(p)!=expected:
            failed.append(name)
    if failed:
        raise ValueError("Missing or modified files: "+", ".join(failed[:20]))
    return {"status":"PASS","files":len(manifest["files"])}

def check_weight(root,path,model):
    cfg=json.loads((Path(root)/"configs/test_protocol.json").read_text())
    expected=cfg["weights_sha256"][model]
    path=Path(path)
    if not path.is_file():
        raise ValueError(f"Missing checkpoint: {path}")
    actual=sha256(path)
    if actual!=expected:
        raise ValueError(f"Checkpoint mismatch for {model}: expected {expected}, received {actual}")
    return actual
