# SCF H→H

Model ID: `centered-trunk-h1-h1-scf-splat`; class `H1StereoCenterFusionOIDN`.

The two eyes run official `enc_conv0/1` at H, then splat the resulting 32-channel
features using freshly reconstructed H-level depth/camera maps. Source importance
and support-normalized symmetric convolutional fusion follow SCF (66→32→32).
The fused central feature is pooled to H/2 and runs the official shared trunk
through `dec_conv2b`. Its 64 channels are upsampled to H in center space, then
gathered back using the **same H-level map** as the source splat. Each eye
concatenates the returned 64 channels with its own original 9 input channels;
official `dec_conv1a/1b/0` reconstruct that eye's RGB.

This is not RGB-space warp and not an independent full mono fallback. H→H means
both geometric transfers happen at full resolution; the U-Net itself still
contains its official pooling/upsampling hierarchy. Gather is before the native
H decoder, not after a central `dec_conv1b`. All 32 Balanced weight tensors are
loaded unchanged, all parameters trainable. Source importance starts at zero
logits and the final fusion residual convolution at zero.

`build_scf_geometry(..., scales=(1,))` constructs H-level geometry. Defaults for
existing H2/H4 callers remain unchanged; legacy PA geometry is rejected.
The existing isolated WideCanvas geometry/splat implementation is used by the
formal experiment, with horizontal 512-pixel margins (1760×2704 center canvas).
Repository narrow-canvas construction remains available for unit tests.

Formal run: `/data3/syq/stereo-oidn-scf-h1-20261027`, reuse-on only, fresh official
Balanced initialization, 192 stereo pairs across six train scenes, no validation,
kitchen held out. 2000 epochs, full 1760×1680 eye images, two-rank DDP, global eight
pairs, four accumulation steps with one pair/rank/microstep. Same official
L1+MS-SSIM, shared exposure, augmentation, Adam and OneCycle schedule as SCF-H2.
Activation checkpointing reduces training memory without changing forward math.
This run uses eager PyTorch (not `torch.compile`); performance is not a deployment
benchmark. Full-state checkpoint each epoch; independently gated smoke/resume
and evaluation checks precede a fresh formal initialization. End-of-training
four-cohort quality evaluation is chained in a persistent tmux session.
