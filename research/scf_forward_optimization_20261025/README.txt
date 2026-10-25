SCF H4->H4 WideCanvas forward optimization: server source snapshot

This directory preserves the completed 2026-10-25 PyTorch optimization and its
six-case validation summary. It is NOT a portable, ready-to-run deployment package.
The source-inventory.json records the original files and SHA-256 hashes. Live
server files, running training, checkpoints and original benchmark outputs were
not modified by this snapshot.

Accepted implementation: staged.py with packed_gather=True,
batched_fusion=True and compile_parts=True; optimized_forward.py is its adapter.
fast_gather.py is a rejected experimental candidate, not the chosen optimization.
summary.json and stage-timings.csv contain the completed comparison. Paths and
source hashes inside summary.json refer to the original server experiment.

Dependencies requiring configuration before local use:
- The original SCF-H4 experiment's on/common.py, canvas.json and frozen code:
  /data2/syq/stereo-oidn-scf-h4-20261020
- Official-six core.py, sample manifests and related data/cache paths:
  /data2/syq/stereo-oidn-official-six-20260919
- suite_common.py and quality.py:
  /data2/syq/stereo-oidn-rt-comparison-20261021
- The trained epoch-2000 checkpoint, official TZA weights and geometry cache.
The repository's research/stereo_oidn contains the SCF model implementations;
older frozen experiment sources are also in research/server_experiments.
Exact historical reproduction requires the matching frozen dependencies and
weights, not an assumed interchangeability with newer model code.

Review and replace absolute server paths, GPU UUIDs, output/cache locations and
Python environment references before running. No datasets, weights, environment,
generated CUDA/Inductor caches or active scheduler state are included.
Do NOT run training_control.py on another machine unchanged: it controls the
original server SCF-H2 job and is retained only as historical workflow source.

The subsequent OIDN-native-backend review did not implement another optimization.
This snapshot contains the measured compiled-PyTorch path, not a native OIDN port.
