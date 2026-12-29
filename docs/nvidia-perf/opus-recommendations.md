# Bloodshot 3D on the RTX 3070: where the time goes and how to get it back

Independent investigation, 2026-12-29. Checkout `3450ead` (branch `dev`), driver 620.85.02, wgpu-native v29.0.1.1.
No tracked file was changed. Experiments ran in a temporary copy of the repo and in a small Rust replay harness (section 8).

Labels used below:

- **Measured**: run on this machine during this investigation.
- **Projected**: arithmetic on measured parts.
- **Estimate**: judgement, not tested.

## 1. Answer

1. **The GPU is not the limit. The way we trace rays is.** Linux walks a binary BVH in WGSL (`traverse`, `src/linux/trace/gpu/hit.wgsl.inc:114`). The 46 RT cores are never used. The card reports 100% utilization but draws about 100 W of 220 W.
2. **Hardware ray tracing speeds up the path kernel 7-10x (measured).** I ran the real `morning_walk` kernel, with only `traverse()` replaced by a Vulkan ray query. One 1280x720, 24 spp exposure fell from 1005-1465 ms to 141-152 ms.
3. **The kernel win alone gives only about 2.5x per frame.** With `Temporal3D`, about 0.67 s of every frame is CPU work (guides, à-trous filter, reprojection). That must move to the GPU or be replaced.
4. **OIDN runs on this card today.** The official 2.5.1 Linux release includes a CUDA device and takes 8-11 ms per 720p frame (measured). 24 spp + OIDN reached 38.3 dB against a 1024 spp reference. Raw 48 spp reached 29.8 dB.
5. **5-10x is realistic, and more against the current clean recipe.** Ray query + OIDN projects to 0.27-0.36 s/frame. That is 6-8x faster than the 24 spp baseline (2.05 s/frame) and 11-15x faster than the 48 spp `Temporal3D` render (4.0 s/frame).

**Recommended order:** OIDN on Linux, then hardware ray query, then readback and CPU cleanup, then shading work.

**Main design risk:** motion blur. Vulkan ray queries have no time parameter, and 41 of the 217 traceable instances in this film move. Section 5 has a tested answer.

## 2. Ceiling

| | RTX 3070 | M4 Pro, 16 GPU cores |
|---|---|---|
| FP32 | ~20 TFLOPS | ~7 TFLOPS (approximate) |
| Memory bandwidth | 448 GB/s | 273 GB/s |
| Ray traversal in Bloodshot | WGSL software | MetalRT |

On paper the 3070 should beat the Mac by 2-3x. Today it ties or loses because the Mac uses its ray tracing hardware.

What one exposure asks for (measured with counters in the kernel):

| Quantity | Value |
|---|---|
| Rays per exposure | 90.2 million (4.08 per sample) |
| BVH nodes visited per ray | 53.4 |
| Instance transforms per ray | 8.2 |
| Triangle tests per ray | 5.9 |
| Instanced triangles in the scene | 105,240 in 219 draws |
| Current rate | 62-90 Mrays/s, shading included |
| Rate with everything in hardware | ~600 Mrays/s, shading included |

**Trace cost in hardware is small.** Tracing every ray a second time added only 24 ms per exposure. That figure is optimistic because the repeat hits warm caches. It still shows that shading, not tracing, becomes the main cost after the switch.

**Practical floor (estimate):** 60-90 ms per 24 spp exposure, after restructuring shading.

## 3. Where a frame goes now

Measured, steady state, current film settings at 24 spp (`Temporal3D`, 8 candidates, 4 neighbours):

| Phase | Time | Share | Code |
|---|---|---|---|
| Path kernel (GPU) | ~1494 ms | 66% | `path.wgsl.inc:27`, `:573` |
| À-trous filter, 5 passes (CPU, all cores) | ~362 ms | 16% | `filter.c:241`, called at `history.c:96` |
| Guides and echoes (CPU ray tracing) | ~213 ms | 9% | `guide.c:106`, called at `history.c:74` |
| Reprojection of 3 prior frames (CPU) | ~97 ms | 4% | `history.c:173`, `project.c` |
| Readback and unpack | ~37 ms | 2% | `dispatch.c:395`, `:409` |
| Reservoir seed (GPU) | ~8 ms | <1% | `light.wgsl.inc`, `seed` |
| Scene packing and upload | 0.1 ms (4-8 ms on the first frame) | ~0% | `packet.c`, `pt_pack` |
| Evaluation, film look, encoding | ~45 ms | 2% | remainder |
| **Total** | **~2250 ms** | | |

At 48 spp the path kernel took 2.2-3.0 s and the CPU phases did not change.

### Two speeds for the same kernel

The unchanged kernel runs at either ~1005 ms or ~1455 ms per exposure. It can switch within one process.

- Clocks were 1920 MHz in the sampled slow runs, and one second-by-second check showed no other compute process.
- Idle desktop GPU load did not predict which speed I got.
- The all-hardware kernel stayed at 141-152 ms throughout. Only kernels that walk storage buffers were affected.

I did not find the cause. Some early runs also overlapped with other GPU work. **Any A/B test must interleave its variants and report both speeds.** Multipliers below use the full range.

## 4. What I tested on the kernel

All rows replay the same captured exposure (frame 44, 24 spp). "Difference" is relative RMSE against the unmodified kernel, unless noted.

| Variant | Path time | Difference | Verdict |
|---|---|---|---|
| Unmodified WGSL | 1005-1465 ms | 0 | Matches the app's own kernel source |
| Bounds checks and loop bounding off | no clear change | bit-identical | Skip |
| Near-first traversal with a stack | 1528 ms (vs 1434) | bit-identical | Slower, skip |
| Path regeneration | 1097 ms (vs 1005) | bit-identical | Slower, skip |
| 8x4 workgroups | 1482 ms (vs 1412) | bit-identical | Skip |
| Avoiding the 480-byte `Object` copy in `pose` | 1413 ms (vs 1434) | bit-identical | Noise |
| Larger fixed strips in the app | no clear change | same PNG for 120 rows | Skip for now |
| Ray query for static, WGSL for movers | 429-535 ms | 0.035%, 4,488 px | Safe first step |
| Ray query for static, nested query per mover | 238-240 ms | 0.27% (harness artefact likely) | Good option |
| Ray query, 8 shutter slices, movers in a second TLAS | 188 ms | 0.057% vs sliced WGSL | Good option |
| **Ray query, everything in one TLAS** | **141-152 ms** | **0.032%, 4 ids** vs one-slice WGSL | Target |

Findings that change the plan:

- **Tuning the software BVH is a dead end.** The usual fixes did not help.
- **Turn off ray-query initialization tracking.** wgpu adds it by default. It cost 213 ms against 141 ms. Stock wgpu-native already exposes `wgpuDeviceCreateShaderModuleTrusted`.
- **Do not run WGSL inside the ray-query candidate loop.** Swept boxes with a WGSL triangle walk took 533-722 ms.
- **Recompute the hit in WGSL after the hardware picks a triangle.** Reusing the existing watertight test for `t` and `uv` cut differing pixels from 406,825 to 4,488, for little cost.
- **Results repeat exactly.** Three separate processes gave byte-identical output for both hardware variants I checked.
- **Acceleration structures are cheap.** Rebuilding every BLAS and the TLAS took 0.7-1.6 ms.
- **Merging static meshes into one BLAS gained nothing.**

## 5. Motion blur

`pose()` (`hit.wgsl.inc:48`) interpolates each instance at the ray's own time. MetalRT does the same with motion instances (`src/mac/pathtrace_exec_mac.m:449`). Vulkan ray queries cannot.

**What fails:** using shutter slices only for the lookup while shading at the exact time. The surface and its traced copy disagree by up to half a slice, so moving surfaces shadow themselves. The image mean dropped 0.4%.

**What works:** quantize the sample's time itself, so tracing and shading share one pose. In `trace()`:

```wgsl
let t = (floor(draw(n, dim) * S) + .5) / S;
```

Error from quantizing, against continuous time. For scale, 24 spp noise measured 5.6% against the 1024 spp reference.

| Slices | Relative RMSE | Mean change |
|---|---|---|
| 1 (no blur) | 4.3% | <0.001% |
| 8 | 1.25% | <0.001% |
| 32 | 0.65% | <0.001% |

Eight slices suit slow motion. Fast motion can show separate copies, so choose the count from the largest screen-space travel, about one slice per pixel, with a cap.

Options, in the order I would try them:

| Option | Speed | Exact time? | Needs |
|---|---|---|---|
| A. Static in hardware, movers in WGSL | 2.3-2.7x | Yes | Bindings only |
| B. Slices, movers in a second TLAS | 5.3-7.8x | Quantized | Bindings only |
| C. One full TLAS per slice | 7-10x (measured with one slice) | Quantized | An array of TLASes |
| D. Nested query per mover | 4.2-6.1x | Yes | Per-mesh TLAS handles |
| E. `VK_NV_ray_tracing_motion_blur` | Untested | Yes | Ray tracing pipeline, native Vulkan, NVIDIA only |

- **C is blocked in WGSL today.** naga 29.0.4 panicked on `binding_array<acceleration_structure>`. Native Vulkan can select a TLAS by device address.
- **B needs care with precision.** My harness placed slices 16 m apart. At 32 slices that raised the difference to 0.30%. Centre the offsets and keep them small.

**Recommendation:** ship A as the exact mode and B as the fast mode. Consider C or E only if B is not enough.

## 6. Ranked opportunities

### Low-hanging fruit

| # | Change | Effect | Effort | Risk |
|---|---|---|---|---|
| L1 | OIDN with CUDA on Linux | ~2.5x vs the 48 spp recipe at better quality than raw 48 spp (projected) | 2-3 files | Temporal flicker, new optional download |
| L2 | Timing in `BLOODSHOT_GPU_INFO` | None, but everything else needs it | Small | None |
| L3 | Compact readback | ~25 ms/frame (estimate) | Small | Must keep AOV output |
| L4 | Overlap encoding with the next trace | up to ~45 ms/frame (estimate) | Medium | Frame order, error handling |

**L1. OIDN on Linux.**

- `src/linux/trace/integrate_render.h:35` rejects `BLOODSHOT_DENOISE=oidn` outright. Remove that and call a new `src/linux/trace/oidn.c`.
- Follow `src/mac/pathtrace_oidn_mac.m`: `dlopen`, the same quality and aux environment variables, the same error text.
- Start with host buffers. Three float3 images at 720p are 33 MB. CUDA-Vulkan sharing can wait.
- Feed it the raw sum of both lobes, plus `tint` and `normal` from `Guide`.
- Extend `scripts/install-oidn.sh` to Linux x86-64. The archive's SHA-256 matched GitHub's published digest: `743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6`.
- Creating the OIDN device cost ~115 ms, so keep it for the whole process.
- Films must drop `Temporal3D` to gain the full benefit. Otherwise the CPU guides and reprojection still run.

Measured quality for frame 44, one shutter slice, against 1024 spp (Reinhard-style display curve):

| Image | PSNR | Relative RMSE |
|---|---|---|
| 24 spp raw | 26.3 dB | 5.6% |
| 48 spp raw | 29.8 dB | 4.0% |
| 24 spp + OIDN balanced | 38.3 dB | 3.3% |
| 48 spp + OIDN balanced | 39.2 dB | 2.9% |

I did not compare against the current à-trous + `Temporal3D` output, or check flicker across frames.

**L3. Compact readback.** `Pixel` is 96 bytes and is read twice per pixel when denoising, which is 177 MB per frame. `worst`, `next` and most counters are only needed between batches. A small resolve pass can write light, normal/depth, albedo/roughness and ids, at roughly 50-60 bytes per pixel.

### Deeper changes

| # | Change | Effect | Effort | Risk |
|---|---|---|---|---|
| D1 | Hardware ray query | 7-10x on the kernel, best case (measured) | Large | Motion, parity, dependency |
| D2 | GPU guides, filter, reprojection | ~0.67 s to an estimated 20-40 ms | Large | Parity with the CPU version |
| D3 | Shading restructure | 1.5-2x on the remaining kernel (estimate) | Large | Complexity |
| D4 | Fewer CPU fallbacks | Large for affected films | Large | Feature by feature |

**D1. Hardware ray query.** The WGSL language and the device feature are ready. The gap is the C API: stock wgpu-native v29 declares `WGPUNativeFeature_RayQuery` but exports no function to create or build an acceleration structure.

| Route | For | Against |
|---|---|---|
| **Extend wgpu-native (recommended)** | Keeps one WGSL kernel and the current host. wgpu already implements it. My test used the unmodified wgpu 29.0.4 crate. | We must build and pin a patched static library |
| Native Vulkan host in C | Full control, options C and E | New device, memory, sync and shader build code |
| OptiX | Motion and denoiser built in | A second copy of ~4,000 lines of shader, NVIDIA only |

Code to touch for the recommended route:

- `src/linux/compute.c:176-188`: request the feature and its limits when the adapter has them.
- `src/linux/compute.c:243`: use the trusted module call for the ray-query kernel only.
- New `src/linux/trace/gpu/accel.c`: one BLAS per mesh, cached by `bank_version`, and a TLAS per exposure.
- New `src/linux/trace/gpu/accel.wgsl.inc`: a second `traverse()`. Callers stay unchanged, including `path.wgsl.inc:72`, `pane.wgsl.inc:45` and `texture.wgsl.inc:449`.
- `src/linux/trace/gpu/dispatch.c:121`: add a pipeline key bit and pick the traversal file in `compile`.

Details that matter:

- `objects[].mask` uses at most 8 bits, so it fits the hardware instance mask. Strip the extra `256` nearest-shadow bit.
- For `mask==2`, use terminate-on-first-hit, as the WGSL version does.
- Keep a triangle map from (instance, primitive) to the existing `index`, since `Hit.index` is used everywhere.
- Meshes with `BS_SPAN_MOVING`, posed canopies and grooms should stay on the WGSL path at first.
- Paged tables (`pages.wgsl.inc`) need their own check. BLAS input must be a buffer.
- Keep the WGSL traversal. Software adapters, older GPUs and CI need it.

**D2.** Needed only for films that keep `Temporal3D`. Port in this order: filter (362 ms), guides (213 ms), reprojection (97 ms). With OIDN and no `Temporal3D`, all three disappear.

**D3.** After D1, about 120 ms per exposure is shading. Try cheap things first: split the 480-byte `Object` into hot and cold parts, and give the first bounce its own pass because only it runs the reservoir loop. A full wavefront tracer is the last resort. This card reports no useful hardware ray reordering.

**D4.** `pt_layout` (`packet.c`) sends whole films to the CPU for `SphereCloud3D`, `Medium3D`, `MatExt`, `alpha_map`, holdouts and more. Those films gain nothing from D1. Count which ones matter before porting.

## 7. Projected result

Per frame at 24 spp, 1280x720. The full clip is 144 frames.

| Stage | Frame | Clip | vs 24 spp baseline (2.05 s) | vs clean 48 spp (4.0 s) |
|---|---|---|---|---|
| Today, 24 spp + `Temporal3D` | 2.25 s (measured) | 5m24s | 0.9x | 1.8x |
| OIDN, no `Temporal3D` | ~1.6 s | ~3m50s | 1.3x | 2.5x |
| Ray query, CPU denoise kept | ~0.9 s | ~2m10s | 2.3x | 4.4x |
| OIDN + ray query, 190-240 ms kernel | ~0.31-0.36 s | ~45-52 s | 6-7x | 11-13x |
| OIDN + ray query, 150 ms kernel | ~0.27 s | ~38 s | 8x | 15x |
| Plus L3 and L4 | ~0.2 s | ~28 s | 10x | 20x |

- All rows except the first are projections.
- The 48 spp column compares different recipes, justified by the quality table above. At equal samples and equal features, expect 6-9x.
- The Mac takes ~1.5 s/frame for the same film.

## 8. Contracts to protect

- **Same-machine repeatability.** `bloodshot golden` expects exact GPU repeats. Hardware traversal passed three runs. Recheck after driver updates, since the driver owns the BVH.
- **CPU against GPU.** Existing tests already allow small differences on wgpu, for example `pathtrace_sampling_tests.blood:88` and `pathtrace_openpbr_tests.blood:408`. Do not loosen them for D1. Add separate ray-query tests with their own limits.
- **Goldens.** Ray query, time slices and OIDN all change pixels. Each needs an intentional re-record.
- **Frame purity.** Never reuse a previous frame's result in `draw`. A BLAS cache keyed by geometry version is fine. Choose the slice count from the scene, never from timing.
- **Environment.** `BLOODSHOT_TRACE=cpu|wgpu|auto` keep their meaning. Add a value or variable to force hardware on or off, and list it in the resume environment checks (`src/host/capture/render_resume_env.blood`).
- **Resume and history caches** must include the traversal mode, slice count and denoiser in their keys (`history.c` compares `mode` today).
- **Repo gate.** New C files under 750 lines, listed in `c_sources`, no Python.

## 9. Roadmap

Each phase ends with a commit-sized result and a go/no-go check.

### Phase 0: measure properly

1. Add per-phase times to the `BLOODSHOT_GPU_INFO` output: pack, seed, path, readback, guides, filter, merge, post, encode.
2. Add GPU timestamps around the seed and path passes.
3. Add a benchmark tool in Blood: frames 40-52, warm-up frame dropped, variants interleaved, median and minimum reported, power and clocks logged.
4. Look for the cause of the two speeds. Try with the compositor stopped and from a bare TTY.

**Done when** the phases add up to within 3% of wall time.

### Phase 1: OIDN on Linux

1. Extend the installer. Keep the download optional.
2. Add `oidn.c` with host buffers and wire it into `pt_render`.
3. Fail loudly when OIDN is requested but missing. Never fall back silently.
4. Port the hermetic parts of `pathtrace_oidn_tests.blood`.
5. Render the clip at 24 spp and check motion for flicker.

**Go if** 24 spp + OIDN looks at least as good as 48 spp + `Temporal3D` in motion, and the frame time is 1.8 s or less.

### Phase 2: ray-query bindings

1. Build wgpu-native v29.0.1.1 from source, unmodified. Confirm it produces the same images.
2. Add the minimum C functions: create, build and release BLAS and TLAS, and bind a TLAS.
3. Trace one static mesh in a standalone test and compare every hit with the CPU tracer.

**Go if** the patch stays small and hits agree. Otherwise switch to a native Vulkan host.

### Phase 3: ray query, exact mode (option A)

1. Add `accel.c` and `accel.wgsl.inc`, off by default.
2. Send static instances to hardware and movers to a small WGSL tree.
3. Recompute `t` and `uv` in WGSL and turn off initialization tracking.
4. Test panes, glass, shadow groups, scrims, thin triangles and shared edges.

**Go if** the kernel is at least 2x faster, relative RMSE is under 0.1% and repeats are byte-identical.

### Phase 4: fast motion (option B)

1. Quantize time in the kernel. Offer the same setting in the CPU tracer so the two can be compared.
2. Build the sliced mover TLAS with small, centred offsets.
3. Choose the slice count from screen travel. Test a fast-spinning object for visible copies.

**Go if** the kernel takes 250 ms or less per exposure and blur looks continuous. Then make hardware the default under `auto`.

### Phase 5: remove the rest

1. Compact readback (L3).
2. Overlap encoding with tracing (L4).
3. Port the filter, guides and reprojection only if films still need `Temporal3D`.
4. Profile shading with Nsight Graphics before starting D3.

**Done when** `morning_walk` takes 0.3 s/frame or less at 24 spp + OIDN.

## 10. Verification

For every phase:

- **Speed:** interleaved A/B on `morning_walk`, `celadon` and one glass-heavy film. At least five runs each.
- **Correctness:** relative RMSE, mean, differing ids and non-finite counts against the WGSL kernel at 24 spp. Then both against the CPU tracer at 1024 spp.
- **Bias:** mean luminance within 0.05%. This is what caught the self-shadowing bug.
- **Repeatability:** three separate processes, identical hashes.
- **Fallback:** `BLOODSHOT_TRACE=cpu`, ray query disabled, and a software adapter.
- **Memory:** peak VRAM with the desktop open. 8 GB is shared with other apps.
- **Gate:** focused tests while iterating, then `./scripts/bloodshot check` once.

## 11. Limits of this work

- One film and one captured exposure. Scenes with glass, textures, fibres or fog may gain more or less.
- The 141-152 ms result uses one shutter slice, or a frozen pose. Eight full-world slices took 226 ms with tracking on, against 219 ms for one slice, but that layout had precision artefacts.
- `morning_walk` is small. Heavier scenes should favour hardware more, but I did not test that.
- The harness excludes readback, denoising and encoding. The combined pipeline has not been built.
- `VK_NV_ray_tracing_motion_blur`, wavefront shading and the OptiX denoiser were not tested.

**Test files.** The harness source, kernel generator, captured buffers and main kernel variants are in `/tmp/opusperf.NoTg/keep/`. `/tmp` is in memory, so copy that folder before a reboot if you want it.
