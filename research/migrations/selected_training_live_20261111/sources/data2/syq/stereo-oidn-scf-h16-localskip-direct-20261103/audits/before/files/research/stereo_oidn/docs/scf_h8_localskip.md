# SCF H8 LocalSkip-Direct

Model ID: `centered-trunk-h8-h8-scf-local-direct-splat`.

This is the H8 counterpart of H4 LocalSkip-Direct, not a residual variant.
The single central trunk, WideCanvas geometry, splat/gather cuts and native
H4/H2/full-resolution decoders remain unchanged. After gathering the central
H8x112 feature into each eye's coordinates, concatenate the untouched native
pool3 H8x64 feature. A 3x3 176-to-112 convolution, ReLU, and 3x3 112-to-112
convolution produce a signed 112-channel result. There is no final ReLU or
outer residual addition, and no extra private deep encoder or bottleneck.
The same fusion parameters are used for both eyes.

Both fusion convolutions use Dirac initialization with zero bias. At
initialization, the local 64-channel input is ignored and the nonnegative
central return is preserved; this does not guarantee equivalence after
training. The local weights are trainable from the first update. Added
parameter count: 290,528. Official Balanced OIDN's 32 tensors initialize the
mono backbone, without resuming a trained H8 checkpoint or freezing layers.

2026-11-01 experiment:
`/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101`.
Reuse-on only, same 192 training pairs, full 1760x1680 images, 2000 epochs,
two-GPU DDP with global batch eight pairs. Original H8 geometry is reused
read-only after hash verification. Official loss/exposure/augmentation and
optimizer settings are unchanged. Frozen source, dirty-repository backup,
configuration, code/data hashes and automatic final testing are kept there.
