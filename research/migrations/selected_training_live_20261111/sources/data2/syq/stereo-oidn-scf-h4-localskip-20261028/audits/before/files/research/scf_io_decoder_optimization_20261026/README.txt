SCF H4-return conservative IO/decoder optimization (2026-10-26)

Implementation: stereo_oidn/inference_io_decoder.py
CUDA tests: tests/test_inference_io_decoder.py
Server experiment: /data3/syq/stereo-oidn-scf-io-decoder-opt-20261026
See RESULTS.txt, audit.json, fullframe.csv and stages.csv there for final acceptance
and measured results. Do not use preliminary screen/tiled quality flags: their
SSIM autocast scope was inconsistent and was corrected in quality-*.json.

This is an OPTIONAL inference path, not a training/model/checkpoint change.
It retains the previously accepted fused encoder and compiled central path.
Nearest upsample + skip concat + zero channel padding write directly into an
HWC/channels-last tensor using tiled loads/stores. H/2 decoding and the tail
stay channels-last. Conv output is explicitly rounded to FP16 BEFORE adding
bias and applying ReLU; fastMath and reduced-precision accumulators are not
enabled. The remaining separate bias/ReLU passes are intentional.

With a fresh H4-return Staged adapter AFTER loading FP16 CUDA eval weights:

    from stereo_oidn.inference_aligned_tail import configure_h4_inference
    from stereo_oidn.inference_io_decoder import HWCTail, HWCH2, ConservativePU
    adapter = configure_h4_inference(adapter, fuse_encoder=True)
    adapter.fn_h1 = HWCTail(adapter.fn_h1)
    h2 = HWCH2(adapter.net.mono)
    adapter.fn_join = h2.join
    adapter.fn_h2 = h2
    io = ConservativePU(official_pu)
    prep.pack = io.pack
    # Forward under torch.inference_mode() and FP16 autocast as before.
    # Outside autocast, finish the two-eye output using:
    hdr_pair = io.inverse(pu_pair, exposure)

official_pu must be the same official PUTransferFunction object used by the
existing pipeline. Its constants (including the original normalization scale)
are read from its forward function globals; do not substitute differently rounded
constants. Keep exposure, color cleaning, geometry and visibility unchanged.
pack expects cleaned nonnegative FP32 color, two eyes, three channels per AOV;
albedo and normal are cleaned inside the kernel and may be strided.
Intermediate pow/log/exp use the original PyTorch CUDA operations; only surrounding
arithmetic, branch selection and packing are fused. All new buffers are owned
PyTorch tensors. No pointer alias into renderer storage is assumed.

Rebuild adapters after changing weights. Warm up each shape before measuring.
Only the tested H4-return FP16 CUDA inference scope is claimed. Revalidate other
checkpoints/devices/resolutions. No global renderer or frozen training path is
silently redirected. The experiment worker.py demonstrates the real-renderer
integration and preserves per-scene lighting arguments.
Measured on Linux / RTX A6000 / PyTorch 2.8.0+cu126 with Triton. This is not a
native OIDN backend replacement or a validated Windows deployment package.

Rejected: uncoalesced direct join (slower); replacing only H/2 while leaving
the old tail causes extra layout cost. Use the coordinated H/2+tail path.
The earlier fully fused bias-before-half decoder remains rejected for HDR drift.
