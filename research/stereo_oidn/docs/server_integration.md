# Server model integration

New model implementations live in `stereo_oidn/pa_variants.py`, `scf_model.py`,
`scf_geometry.py`, `warp_concat.py`, and `direct_concat.py`.
Use `from stereo_oidn.server_models import build_server_model` and construct with
`build_server_model("pa-vw", weights="/your/rt_hdr_calb_cnrm.tza")`.
The returned paired adapter expects PU-domain inputs [B,2,9,H,W]. This constructor
does not infer exposure or load a trained checkpoint. Supply a family-compatible
geometry object and load matching checkpoints with `strict=True`.

The FP32 wrappers in `transfers.py` were imported verbatim from the frozen
official-six experiment. This is necessary to match PA ablations under AMP;
it changes the old repository's mixed-precision transfer policy, not its network
weights or geometry equations. Old exact source remains in experiment snapshots.

Training/evaluation entry points and original configurations are versioned in
`research/server_experiments/`. These historical scripts retain path and audit
contracts; see that directory's README before using them on a new host. Merely
importing a model is not verification of a complete relocated training pipeline.

Run portable CPU model checks from `research/stereo_oidn`:

```bash
PYTHONPATH=. SERVER_OIDN_TEST_WEIGHTS=/your/rt_hdr_calb_cnrm.tza \
  python -m pytest tests/test_server_models.py tests/test_scf_oidn.py
```

Use Python 3.12 and `requirements-server.txt` for this experiment family. The
legacy `train` extra pins a different torch version; do not treat it as the
environment lock for server experiments. No Windows-only lockfile is required.
