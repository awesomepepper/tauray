# Third-party notices for the stereo OIDN research prototype

This file covers the Python research prototype under `research/stereo_oidn`.
Tauray's existing third-party source dependencies retain their own notices and
licenses in their respective directories.

## Intel Open Image Denoise

The mono network topology and the terminology used by this prototype are based
on Intel Open Image Denoise (OIDN). OIDN is developed by Intel Corporation and
distributed under the Apache License 2.0.

- Project: https://github.com/RenderKit/oidn
- License: https://github.com/RenderKit/oidn/blob/master/LICENSE.txt
- Reference release: v2.5.1
- Reference commit: `6602ee2ca38a1a2a02135beed8f6e68eed630180`

No OIDN model weights or OIDN source files are copied into this prototype.

## PyTorch

Training, automatic differentiation, and the reference model implementation use
PyTorch. PyTorch is distributed under its BSD-style license.

- Project: https://pytorch.org/
- License: https://github.com/pytorch/pytorch/blob/main/LICENSE

PyTorch is an optional Python dependency and is not vendored in this repository.

## OIDN PU2 perceptual-uniform encoding

`stereo_oidn.losses.pu_encode` is a tensor-oriented reimplementation of the
piecewise PU2 transfer and `pu_forward(65504)` normalization in OIDN v2.5.1
`training/color.py`.  The constants, branch boundaries, and normalization are
retained for training parity.  That OIDN source is Copyright Intel Corporation
and licensed under the Apache License 2.0, as noted above.

The curve fitted by OIDN is based on:

> Tunc O. Aydin, Rafal Mantiuk, and Hans-Peter Seidel, "Extending Quality
> Metrics to Full Luminance Range Images," Human Vision and Electronic Imaging,
> 2008.

## Multi-scale structural similarity

The MS-SSIM loss follows the metric described in:

> Zhou Wang, Eero P. Simoncelli, and Alan C. Bovik, "Multiscale structural
> similarity for image quality assessment," Asilomar Conference on Signals,
> Systems and Computers, 2003.

The implementation in `stereo_oidn.losses` is written directly with PyTorch
operators and does not copy a third-party Python implementation.
