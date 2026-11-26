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

## Compact reservoir addressing

The four-candidate explicit path reserves consecutive work items for each pixel's refreshed slots. The refresh mask stores the first index alongside its bits. Phase A writes scratch reservoirs in work order. Spatial writes final reservoirs to a bounded strip after the fixed slot tiles. On the next frame reprojection uses the previous mask and the rank of the slot bit to find the record, remaps scene IDs, and copies it to the new stable slot. Unrefreshed slots and items beyond the strip retain their fixed addresses.

The strip can hold approximately one screen of records. At 1280×720 with 12 slots, two strips and the extra mask channel add 116 MiB to the allocation estimate. The strip shrinks to fit the device's image dimensions and estimated available memory.

The following runs compare against `ef61ef0` on the same RTX 4090. Both builds use the resolution, seed and settings above. Timings are medians of three interleaved run medians over replay frames 5–57. PSNR is the mean sRGB PSNR of frames 0, 30 and 59 against the 8192-spp references.

| Scene | Reprojection before / after (ms) | Phase A before / after (ms) | Spatial before / after (ms) | GPU frame before / after (ms) | PSNR before / after (dB) |
|---|---:|---:|---:|---:|---:|
| Modern Hall | 3.044 / 3.227 | 1.578 / 1.155 | 6.077 / 4.571 | 12.438 / 10.681 | 22.450 / 22.448 |
| Kitchen | 2.944 / 3.145 | 1.998 / 1.340 | 6.234 / 3.980 | 12.694 / 10.003 | 20.521 / 20.513 |
| Bathroom 2 | 2.897 / 3.018 | 1.809 / 1.183 | 5.083 / 3.226 | 11.461 / 9.110 | 23.031 / 23.044 |
| Cornell Box | 3.003 / 3.185 | 1.068 / 0.650 | 3.201 / 1.829 | 8.722 / 7.020 | 32.312 / 32.317 |

Two Kitchen pilot runs also tested caching the position and reconnection class for donor selection in Phase A. Using these records to reject incompatible candidates cost 4.18–4.24 ms in Spatial. Ranking candidates from the cache with full reconstruction for ambiguous choices cost 4.88–4.89 ms. The corresponding compact layout with the existing scoring loop took 4.06–4.11 ms. The production path retains the existing scoring and slot order.

A separate three-run interleaved Kitchen comparison measured 4.034 ms for compact V1 and 2.973 ms for native ReSTIR PT's trace and gather combined. A diagnostic build mirrored final reservoirs to their fixed addresses and compared all four fields on subsequent reprojection. Single-pass and two-pass runs with default and reduced strip capacities checked 2,686,872 dense reads and 6,176,166 donor worklist lookups with zero mismatches.

## Early plane rejection in donor selection

The candidate-parallel path computes the hit position before reconstructing the material. A plane score below the compatibility threshold or no higher than the best accepted slot cannot win. Surviving candidates use the existing full compatibility test. The serial path retains full surface evaluation before ranking.

Comparison against `a3af8c7` on the RTX 4090 uses the replay and quality settings above. Each timing run started below 5% total GPU utilization, with encoder and per-process utilization logged. The table includes all final interleaved runs, including repeats for scenes with timing outliers.

| Scene | Runs per build | Spatial before / after (ms) | GPU frame before / after (ms) | Mean sRGB PSNR before / after (dB) |
|---|---:|---:|---:|---:|
| Kitchen | 5 | 4.030 / 3.708 | 9.971 / 9.580 | 20.512 / 20.507 |
| Modern Hall | 5 | 4.566 / 3.919 | 10.687 / 10.044 | 22.446 / 22.450 |
| Bathroom 2 | 3 | 3.246 / 2.709 | 9.086 / 8.630 | 23.050 / 23.034 |
| Cornell Box | 7 | 1.829 / 1.651 | 7.066 / 6.901 | 32.315 / 32.316 |

At production resolution the instrumented Kitchen replay visited 48.55 million candidate slots and entered full domain reconstruction 20.82 million times. The verifier compared the selected slot and encoded FirstHit against the original loop in the same invocation. All four production-resolution parallel replays matched. A separate pilot reusing the winning slot's reservoir address measured 4.07–4.23 ms by itself; combining it with plane rejection gave 3.67–3.74 ms, overlapping the 3.69–3.72 ms range for plane rejection alone.

Five interleaved Kitchen runs gave 3.698 ms for V1 and 3.120 ms for native trace plus gather. In the direct 16-candidate diagnostic, applying the early comparison changed 75 of about 8.37 million selections. Keeping the serial path on the original selection order restored agreement on a repeat with 8,369,056 comparisons.

## Packed history texels

The explicit four-candidate V1 path places the four 16-byte reservoir fields in a 2×2 RGBA32UI tile. History copies can access the entire record in one image. Radiance and PDF use their original float bit patterns. Logical slot coordinates, the overflow path and the 64-byte payload are preserved. The renderer uses separate images if the packed extent or allocation size exceeds the reported device limits.

The baseline is `f60e9fe` with the same owner and copy timestamps as the new build. Each pair below gives before / after on the RTX 4090 using the replay settings above. Each launch started below 5% total GPU utilization. Total utilization, video engines and background processes including UU Remote were sampled. Four interleaved runs per build and scene included a repeat pair. Two frame-time outliers more than 10% above their configuration median were excluded after repeating (Kitchen baseline 11.10 ms and Cornell Box packed 7.23 ms). Entries are medians of the remaining run medians over replay frames 5–57. Parent reprojection timing also includes synchronization. PSNR averages frames 0, 30 and 59 against the 8192-spp references, with one seed.

| Scene | Owner selection (ms) | History copy (ms) | Reprojection (ms) | GPU frame (ms) | Frame time saved | sRGB PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Kitchen | 0.407 / 0.483 | 2.744 / 1.821 | 3.154 / 2.308 | 9.647 / 8.666 | 10.2% | 20.517 / 20.524 |
| Modern Hall | 0.428 / 0.516 | 2.830 / 2.009 | 3.268 / 2.532 | 10.075 / 9.274 | 7.9% | 22.453 / 22.455 |
| Bathroom 2 | 0.403 / 0.478 | 2.720 / 1.815 | 3.128 / 2.299 | 8.687 / 7.769 | 10.6% | 23.029 / 23.045 |
| Cornell Box | 0.419 / 0.490 | 2.767 / 1.993 | 3.198 / 2.496 | 6.885 / 6.092 | 11.5% | 32.292 / 32.322 |

On Kitchen the median number of destination slots receiving history was 3,613,524 of 11,059,200 (32.7%) per frame in a separate stats run. Packed storage reduced history copy time by 0.92 ms, and owner selection cost an additional 0.08 ms. Moving projection before reservoir validation, reusing the RIS load and sharing the receiver between spatial candidates showed no consistent frame-time gain in the pilot runs. Copying a pixel's occupied slots serially increased copy time to 9.29–9.39 ms.

The static one-slot regression produced bit-identical RGB to the baseline for eight frames each with single-pass and two-pass reprojection. Vulkan validation covered direct and explicit worklists, partial workgroups, the separate-image fallback at 16385×7, reservoir age telemetry, and native ReSTIR. All 60 dynamic frames per scene were checked for finite RGB.

## Bidirectional shift evaluation

The candidate-parallel compute shader calls the hybrid shift from a two-iteration loop marked `[[dont_unroll]]`. Iteration one maps the receiver path to the donor for canonical MIS. Iteration two maps the donor path to the receiver, updates the path and evaluates its contribution. The ray generation path requests loop unrolling. Candidate count, eligibility, visibility, confidence, merge order and refresh scheduling are preserved.

On the baseline Kitchen diagnostic frame, 645,017 mesh receivers examined 4,129,696 slots and accepted 1,660,527 donors for bidirectional mapping. Single-frame cutoff probes measured 1.07 ms through donor and reservoir preparation and 2.97–3.17 ms through mapping. These are separate instrumented dispatches with diagnostic writes. Their difference estimates the mapping cost. Wider groups helped the original shader but did not consistently improve the loop variant across scenes. The production workgroup still uses 32 lanes.

RTX 4090 with the replay settings above. Both V1 builds use the same executable and their respective shader sources. Values are before (`c17d275`) / after. Timings are medians of interleaved run medians over replay frames 5–57. Each run began below 5% total GPU utilization with video and background process activity monitored. Repeat runs are included. PSNR is the three-frame mean against the 8192-spp references.

| Scene | Runs per V1 build | Spatial (ms) | Shading including scheduling (ms) | GPU frame (ms) | sRGB PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Kitchen | 6 | 3.738 / 2.879 | 5.266 / 4.404 | 8.994 / 8.282 | 20.517 / 20.523 |
| Modern Hall | 4 | 4.072 / 3.042 | 5.576 / 4.639 | 9.740 / 9.341 | 22.449 / 22.455 |
| Bathroom 2 | 5 | 2.784 / 2.471 | 4.175 / 3.908 | 7.854 / 7.917 | 23.032 / 23.054 |
| Cornell Box | 4 | 1.640 / 1.511 | 2.554 / 2.425 | 6.272 / 6.148 | 32.329 / 32.310 |

In the same Kitchen sessions native ReSTIR PT took 3.074 ms for spatial trace plus gather, 5.297 ms for its main stage and 5.867 ms per GPU frame (5 runs).

A same-invocation comparison on 319×181 dynamic replays checked every contribution and shifted path field for 5,817,613 donors across all four scenes. All bit patterns matched. The check compares floating-point bit patterns so identical nonfinite intermediate Jacobians in the two paths also compare equal. All 60 full-resolution output frames per scene and build had finite RGB. In a one-slot static scene, all eight RGB frames matched bit for bit in each reprojection mode. The GPU regression also covered partial workgroups, direct and explicit dispatch, and multiframe single-pass and two-pass reprojection.

## Two-pass history reprojection

The scene stage checks whether every previous mesh instance and point light still maps to its original index. On those frames V1 can arbitrate destination slots without reading the source reservoir. With packed storage, four adjacent shader invocations each copy one 16-byte texel of the winning reservoir. One also copies the first hit, radiance, optional update frame and occupancy mask. A 64 × 4 workgroup covers 16 × 4 pixels in one slot layer. When previous IDs change, the copy shader validates and remaps the complete record before publishing the slot.

Baseline `d5cf5d1`, RTX 4090, same replay settings and resolutions as above. Each cell gives before / after. Each timing is the median of 6 run medians per build, alternating build order between pairs. Each run contributes 53 GPU frames after warmup. The total GPU utilization at launch ranged from 2% to 4%. Video activity and per-process GPU activity including the remote viewer were monitored. PSNR averages frames 0, 30 and 59 against the 8192-spp linear RGB references after sRGB encoding.

| Scene | Claim slots (ms) | Copy history (ms) | Reprojection (ms) | GPU frame (ms) | sRGB PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| Kitchen | 0.483 / 0.257 | 1.837 / 1.514 | 2.327 / 1.776 | 8.140 / 7.570 | 20.526 / 20.516 |
| Modern Hall | 0.516 / 0.278 | 2.008 / 1.662 | 2.529 / 1.947 | 8.363 / 7.696 | 22.452 / 22.449 |
| Bathroom 2 | 0.479 / 0.255 | 1.808 / 1.503 | 2.295 / 1.763 | 7.492 / 6.885 | 23.026 / 23.044 |
| Cornell Box | 0.492 / 0.279 | 2.004 / 1.672 | 2.513 / 1.957 | 6.138 / 5.512 | 32.322 / 32.324 |

The native ReSTIR PT Kitchen GPU frame took 5.946 ms in 4 runs with the same camera replay.

The Kitchen pilot isolated slot arbitration at about 0.48 ms before and 0.26 ms after skipping redundant reads. Letting a single invocation copy all four packed fields without remapping took about 1.96 ms, compared with about 1.84 ms for the original copy. Splitting the copy between four invocations reduced the measured transfer time with the original atlas layout.

The static single-slot test matched all eight RGB frames bit for bit in both single-pass and two-pass mode. The 16385 × 7 separate-image test also matched all eight frames with age telemetry enabled. Dynamic replays checked over 11.2 million source slots against the original ID validation. A light deletion and renumbering exercise covered 17,420 fallback slots. On the single-slot scene with material, lighting and topology mutations, the fast path matched forced remapping bit for bit on all 24 frames in each reprojection mode. All 60 full-resolution RGB frames per scene and build were finite.
