"""Mechanical benchmark-only copy: hoist a static 2-element CUDA constant.

No training source is edited. Unchanged forward outputs are checked against
the original implementation before accepting measurements.
"""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parent
SRC=Path("/data2/syq/stereo-oidn-scf-h4-20261020/code/stereo_oidn")
(P/"code").mkdir(exist_ok=True)
replacements={
    "scf_model.py":("ratio = source.grid.new_tensor((cw/geometry.image_size[1], ch/geometry.image_size[0]))",
                    "ratio = self._canvas_ratio"),
    "scf_h4_model.py":(
        "ratio = source.grid.new_tensor(\n            (cw / geometry.image_size[1], ch / geometry.image_size[0])\n        )",
        "ratio = self._canvas_ratio"),
}
records={}
sha=lambda b:hashlib.sha256(b).hexdigest()
for name,(before,after) in replacements.items():
    src=SRC/name
    s=src.read_text()
    assert s.count(before)==1
    dest=P/"code"/name
    dest.write_text(s.replace(before,after))
    records[name]=dict(source=str(src),source_sha256=sha(src.read_bytes()),
                       copy=str(dest),copy_sha256=sha(dest.read_bytes()),
                       only_replacement=dict(before=before,after=after))
(P/"graph-copy.json").write_text(json.dumps(records,indent=2)+"\n")
