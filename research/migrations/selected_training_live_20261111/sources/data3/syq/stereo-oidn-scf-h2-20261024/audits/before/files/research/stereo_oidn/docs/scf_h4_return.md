# SCF-H4→H4

Model ID: `centered-trunk-h4-h4-scf-splat`; portable server factory: `scf-h4`.

This is an independent SCF ablation, not the earlier C1 model. Source importance,
soft splat, symmetric concat fusion, single center trunk, native pool1 skip, and
official eye decoder are unchanged. Gather the center H4×96 feature using the
same H4 grid and validity used for splatting, then upsample in native-eye space
to H2. H2 geometry is not consumed. Parameter keys and shapes match SCF, but
checkpoint model identity differs; matching tensor shapes are not permission to
resume an old architecture's optimizer state.

The module supports original SCF geometry and the isolated WideCanvas package.
The 2026-10-20 formal experiment keeps the completed WideCanvas dimensions and
training protocol, changing only gather/upsample order:
`/data2/syq/stereo-oidn-scf-h4-20261020/PROTOCOL.txt`.
The legacy PA dataset loader is deliberately rejected: use the depth/camera-aware
SCF loader. No automatic exposure or data preprocessing is selected by the model.

Same-scale routing avoids independently sampled H2 return depths, but does not
make splat/gather invertible or solve invalid depth, collisions, or finite canvas
coverage. It may reduce fine boundary resolution. Quality requires measurement.
