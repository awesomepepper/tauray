"""Verify same live raw inputs, actual changed HDR outputs, and final EXR parity."""
import hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
methods=('rt-balanced','rt-high','mono-ft','scf-h4-wide')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    baseline=None;records={}
    for m in methods:
        d=P/'live'/('verify-v2-'+m)
        parity=json.loads((d/'renderer-output-parity.json').read_text());assert parity['exact_equal']
        with np.load(d/'raw-frame0.npz') as z:a={k:z[k] for k in z.files}
        if baseline is None:baseline=a
        else:
            for k in a:assert np.array_equal(a[k],baseline[k],equal_nan=True),(m,k)
        output=np.load(d/'expected-frame0.npy');assert np.isfinite(output).all()
        noisy=np.nan_to_num(a['color'],nan=0.,posinf=0.,neginf=0.).clip(0)
        delta=float(np.sqrt(np.mean((output.astype(np.float64)-noisy)**2)));assert delta>0
        records[m]=dict(equal_raw_aovs=True,changed_hdr_rmse=delta,output_sha256=sha(d/'expected-frame0.npy'),renderer_output=parity)
    (P/'preflight-audit.json').write_text(json.dumps(dict(complete=True,methods=records),indent=2)+'\n')
if __name__=='__main__':main()
