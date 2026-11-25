# SSC-ReSTIR V1 candidate-parallel spatial reuse

RTX 4090, seed 20260804, adaptive lattice with two fixed and two adaptive proposals, refresh rate 0.70, explicit worklist and two-pass reprojection. The control used the `d079f04` shaders and serial dispatch. Both paths used the same camera replay, sampling configuration and slot-local history.

| Scene | Resolution | GPU frame before / after (ms) | Spatial before / after (ms) | sRGB PSNR before / after (dB) |
|---|---|---:|---:|---:|
| Modern Hall | 1024×1024 | 18.470 / 12.778 | 12.121 / 6.253 | 22.4506 / 22.4457 |
| Kitchen | 1280×720 | 15.432 / 12.577 | 8.920 / 6.094 | 20.5056 / 20.5248 |
| Bathroom 2 | 1280×720 | 16.662 / 11.660 | 10.242 / 5.264 | 23.0168 / 23.0509 |
| Cornell Box | 1024×1024 | 10.063 / 8.881 | 4.458 / 3.392 | 32.3101 / 32.3227 |

Each timing is the median of three interleaved run medians over replay frames 5–57, following 16 warmup frames. Each PSNR is the mean of the full-frame sRGB scores at frames 0, 30 and 59 against 8192-spp references. The image comparison used one seed. Individual floating-point RGB values differed between implementations.

## Kitchen experiments

| Spatial implementation | Phase A (ms) | Spatial (ms) | GPU frame (ms) |
|---|---:|---:|---:|
| Serial, original scoring and donor reconstruction | 1.98–2.03 | 8.88–8.95 | 15.48–15.83 |
| Serial, same scoring, load winning domain from a Phase A buffer | 2.52–2.91 | 9.22–9.73 | 16.20–18.20 |
| Parallel candidates, reconstruct the winning domain again | 1.97 | 7.32–7.51 | 13.69–13.91 |
| Parallel candidates, retain the winning domain in its candidate lane | 1.98–2.02 | 6.05–6.13 | 12.55–12.56 |

These ranges cover two pilot run medians per implementation. The materialized cache used full-precision 152-byte domain records indexed by compact work item and an index in Phase A scratch alpha. A missing record used the existing reconstruction path. Keeping the winning domain in its lane removes the second reconstruction and the global cache traffic. Early rejection using constant material roughness gave overlapping timings with the existing selection loop. The committed implementation retains the existing slot scoring and tie order.

For the diagnostic comparison, the optimized and original selectors evaluated the same proposed neighbor and receiver in one shader. Four adaptive-lattice scenes and two additional Kitchen neighbor modes produced 21,631,041 comparisons with zero differences in winning slot or FirstHit. Each accepted candidate's mapping seed also matched the serial merge sequence. Vulkan synchronization validation covered partial tiles, direct dispatch and explicit dispatch with zero and sixteen candidates. The opt-in GPU regression can be run with `python test/ssc_restir_spatial_gpu.py <tauray-executable>`.
