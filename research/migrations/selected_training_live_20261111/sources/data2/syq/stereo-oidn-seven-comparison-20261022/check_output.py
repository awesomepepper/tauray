"""Compare worker HDR values with final renderer EXRs (includes writeback)."""
from pathlib import Path
import json,sys
import numpy as np
import OpenEXR
p=Path(sys.argv[1])
raw=np.load(p/"expected-frame0.npy").clip(0,65504)
# This Vulkan rgba16f imageStore path rounds positive values toward zero.
# Model CPU/GPU parity is checked separately; here explicitly check the
# renderer's storage conversion instead of silently accepting image errors.
nearest=raw.astype(np.float16)
bits=nearest.view(np.uint16).copy()
bits -= (nearest.astype(np.float32)>raw).astype(np.uint16)
expected=bits.view(np.float16).astype(np.float32)
actual=[]
for eye in range(2):
    f=OpenEXR.File(str(p/f"eye_{eye}_0.exr"))
    channels=f.channels()
    if "RGB" in channels:a=channels["RGB"].pixels
    elif "RGBA" in channels:a=channels["RGBA"].pixels[...,:3]
    else:a=np.stack([channels[k].pixels for k in ("R","G","B")],-1)
    actual.append(a.transpose(2,0,1).astype(np.float32))
actual=np.stack(actual)
diff=actual-expected
record=dict(max_abs=float(np.abs(diff).max()),rmse=float(np.sqrt((diff**2).mean())),
    conversion="positive HDR -> rgba16f round toward zero -> linear tonemap -> EXR",
    exact_equal=bool(np.array_equal(actual,expected)),shape=list(actual.shape))
assert np.isfinite(actual).all() and record["max_abs"]<1e-5,record
(p/"renderer-output-parity.json").write_text(json.dumps(record,indent=2)+"\n")
print(record)
