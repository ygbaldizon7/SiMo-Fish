"""Non-destructive dataset audit and reconstruction of the session split."""
import csv
import json
import math
import re
import shutil
from pathlib import Path
from PIL import Image

SESSIONS = {
    'train': ['20250217083241','20250217093620','20250217093823','20250217094206',
              '20250217094914','20250219075804','20250318110000'],
    'validation': ['20250320110000','20250320160000'],
    'test': ['20250218120550','20250322120000','20250322160000'],
}
EXPECTED = {'train': (124,3017), 'validation': (48,1104), 'test': (72,1612)}


def label_count(path):
    count = 0
    for line_no, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) < 7 or len(values) % 2 != 1 or values[0] != 0:
            raise ValueError(f'{path}:{line_no}: expected class 0 and >=3 polygon vertices')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values[1:]):
            raise ValueError(f'{path}:{line_no}: nonfinite or out-of-range coordinate')
        count += 1
    return count


def audit(source):
    source = Path(source)
    images = sorted((source/'images').iterdir())
    labels = {p.stem for p in (source/'labels').glob('*.txt')}
    if len({p.stem for p in images}) != len(images):
        raise ValueError('Duplicate image stems')
    if labels != {p.stem for p in images}:
        raise ValueError('Image/label stem mismatch')
    rows = []
    for image in images:
        m = re.match(r'^(\d{14})(?:_|$)', image.name)
        session = m.group(1) if m else ''
        split = next((s for s, ids in SESSIONS.items() if session in ids), 'excluded_generic')
        with Image.open(image) as im:
            width, height = im.size
            im.verify()
        if (width,height) != (1920,1080):
            raise ValueError(f'Unexpected dimensions: {image}')
        rows.append(dict(image=image.name, session=session, split=split,
                         instances=label_count(source/'labels'/f'{image.stem}.txt'), width=width, height=height))
    counts = {s:(sum(r['split']==s for r in rows), sum(r['instances'] for r in rows if r['split']==s)) for s in EXPECTED}
    if counts != EXPECTED:
        raise ValueError(f'Dataset counts differ from frozen split: {counts}')
    return rows, counts


def require_new_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input and output directories must not overlap')
    if output.exists():
        raise ValueError(f'Output already exists; choose a new directory: {output}')


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require_new_output(source, output)
    rows, counts = audit(source)  # Audit before writing; never repair labels.
    output.mkdir(parents=True)
    for row in rows:
        if row['split'] == 'excluded_generic':
            continue
        for kind, name in [('images', row['image']), ('labels', Path(row['image']).stem+'.txt')]:
            dest = output/kind/row['split']/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/kind/name, dest)
    with (output/'manifest.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    # JSON quoting is valid YAML scalar quoting, including Windows paths.
    (output/'dataset.yaml').write_text('path: '+json.dumps(output.as_posix())+'\ntrain: images/train\nval: images/validation\ntest: images/test\nnames:\n  0: fish\n')
    (output/'counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    return counts
