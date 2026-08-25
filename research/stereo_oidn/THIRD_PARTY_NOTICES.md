# Third-party notices

## Intel Open Image Denoise

The Stereo-OIDN research pipeline implements the balanced U-Net architecture
and PU2 preprocessing contract from Intel Open Image Denoise (OIDN) 2.5.1 and
can initialize it from the official trained weights.

- Project: https://github.com/RenderKit/oidn
- OIDN source commit: `6602ee2ca38a1a2a02135beed8f6e68eed630180`
- Weights project: https://github.com/RenderKit/oidn-weights
- Weights commit: `28883d1769d5930e13cf7f1676dd852bd81ed9e7`
- Selected artifact: `rt_hdr_calb_cnrm.tza`
- License: Apache License 2.0
- License text: https://github.com/RenderKit/oidn-weights/blob/28883d1769d5930e13cf7f1676dd852bd81ed9e7/LICENSE.txt

The trained weight archive is not vendored in this repository.  Users provide
a local, hash-verified copy for fresh training.  Checkpoints and reports record
the exact source commits, artifact digest, license identifier, tensor coverage,
and model-specific application target.
