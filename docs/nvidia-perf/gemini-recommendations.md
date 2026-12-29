# Bloodshot Linux NVIDIA RTX 3070 Performance Investigation & Recommendations (Gemini)

**Target hardware:** Omarchy Linux x86-64 · NVIDIA GeForce RTX 3070 (Ampere GA104: 5,888 CUDA cores, 46 2nd-gen RT Cores, 184 Tensor Cores, 448 GB/s GDDR6, 8 GiB VRAM, 8 GiB Resizable BAR, 220 W TDP) · Driver `620.85.02` (`nvidia-utils` + `linux-omarchy-nvidia-open`, Vulkan 1.4.357, CUDA 13.5).

**Reference workload:** `morning_walk` (`src/examples/studies/morning_walk/`, ~35k triangles, 1280×720 @ 24 fps, 144 frames / 6.0 s, 5 bounces, 180° shutter).

---

## 1. Measured Baseline & Telemetry

| Configuration | Machine / Backend | Total (144 f) | Per Frame | Avg GPU Util | Avg / Peak Power | VRAM BW | Visual Quality |
|---|---|---:|---:|---:|---:|---:|---|
| 24 spp baseline (spatial) | RTX 3070 (`wgpu` + NVENC) | 4m 56s *(3m 36s idle)* | 2.05 s *(1.50 s idle)* | 69.4% (14.5% at 0%) | 84.9 W / 99.8 W | 1.6% | Grainy |
| 48 spp + `Temporal3D` (`history: 3`) + ReSTIR DI | RTX 3070 (`wgpu` + NVENC) | 9m 39s | 4.02 s | 79.4% (3.7% at 0%) | 91.7 W / 124.8 W | 1.8% | Clean |
| 24 spp baseline (spatial) | Apple M4 Pro (16 GPU cores, MetalRT) | 3m 32s | 1.47 s | — | — | — | Grainy |
| 24 spp + Metal OIDN 2.5.1 | Apple M4 Pro (MetalRT + OIDN) | **3m 39s** | **1.52 s** | — | — | — | **Cleanest** |

### First-Principles Ceiling Check
- `1280 × 720 = 921,600` px; at 24 spp × ~5 bounces (+ NEE shadow rays), the scene traces **~180M rays/frame**.
- An RTX 3070's 46 Ampere RT Cores sustain ~10–15 Grays/s in hardware, and its 184 Tensor Cores denoise 720p via OIDN CUDA in **~15–40 ms/frame**.
- First-principles hardware ceiling for a clean 24 spp 1280×720 frame of `morning_walk` on an RTX 3070 is **~100–250 ms/frame** (**~15–35 seconds for all 144 frames** — **~13–25× faster** than today's 9m 39s clean Linux render and **~5–7× faster** than the M4 Pro Mac mini).
- Telemetry confirms the GPU is **severely under-utilized at the silicon level** despite `nvidia-smi` reporting 70–80% SM busy: board power sits at **~92 W / 220 W (~42% TDP)**, VRAM bandwidth is **1.8%**, **RT Cores are 0% used**, and **Tensor Cores are 0% used**.

---

## 2. Root-Cause Bottlenecks in the Current Linux Codebase

1. **No hardware ray tracing (`VK_KHR_ray_query` / RT Cores unused) + stackless unordered rope-BVH traversal (`src/linux/trace/gpu/hit.wgsl.inc:126-172`)**
   - `wgpu-native` WGSL compute shaders cannot invoke NVIDIA's 46 RT Cores; all ray-box and ray-triangle intersections run in scalar FP32 on CUDA cores.
   - `traverse()` uses a stackless rope BVH (`if (a.list == none) { i++; continue; }`) that **always visits the left child before the right child**, regardless of ray direction. Rays entering from the opposite side visit the far subtree first, preventing early `h.t` culling and roughly doubling visited nodes and triangles.
   - Every candidate triangle executes full canonicalized Woop (`wtEdge` × 3) plus `triPlaneT` (computing 3 edge lengths, cross product, and division) in software (`hit.wgsl.inc:150-169`).
   - For moving instances, `pose(id, t)` recomputes `srtQuat` / `srtEval` / 3×3 dual matrix inverse inside the per-ray TLAS leaf loop (`hit.wgsl.inc:50-74, 141`).
   - Combined with the 700-line megakernel (`src/linux/trace/gpu/path.wgsl.inc`), high register pressure and branch divergence stall warps, explaining 80–100% SM occupancy alongside only ~92 W power and 1.8% VRAM bandwidth.

2. **No OIDN denoiser on Linux (`src/linux/trace/integrate_render.h:35-37`)**
   - `BLOODSHOT_DENOISE=oidn` is explicitly rejected on Linux, even though the Linux tracer already produces beauty, albedo, and normal guide buffers (`e->output`, `e->guide`) and macOS already dynamically loads `libOpenImageDenoise`.
   - Without neural denoising, achieving clean video on Linux requires doubling `spp` + adding `Temporal3D` + ReSTIR DI + 5 CPU A-Trous passes (turning a ~3.5m render into a ~9.6m render).

3. **Per-frame TDR pacer reset + 21–32 synchronous GPU drains per frame (`src/linux/trace/gpu/dispatch.c:273-387`, `src/linux/trace/gpu/tile_policy.h:76-102`)**
   - `pt_pacer_init()` resets to a tiny `8 rows × 1 spp` probe on **every single frame**, ramping up conservatively to stay under `PT_BATCH_TARGET_MS = 250.0` ms and calling `flush_batch()` (`wgpuQueueSubmit` + blocking `wgpuDevicePoll`) **21 times/frame at 24 spp** and **32 times/frame at 48 spp**.
   - Each strip reads back `96 B/pixel × 2 planes` synchronously before starting the next strip, inserting pipeline bubbles between every batch.

4. **Serial CPU post-processing & PCIe readback between frames (`src/linux/trace/integrate_render.h:101-106`, `src/linux/trace/filter.c`, `src/linux/trace/history.c`)**
   - Every frame reads back 110–145 MB of `Pixel` buffers to CPU RAM, then runs the 3–5 pass A-Trous denoiser (`pt_filter`), temporal merge (`pt_temporal`), `CinemaGrade`, and FFmpeg pipe on the CPU while the GPU sits at `0%` (~250–300 ms/frame, 14.5% of total wall time at 24 spp).
   - Compare with macOS `f44`: `setup_ms=0.01`, `blas_ms=0.00`, `accel_ms=1.08`, `grade_ms=0.60`.

5. **Temporal history cache ceiling (`src/linux/trace/history.c:10`)**
   - `CacheBytes = 512 << 20` caps 1280×720 (`118 MB/slot`) to 4 resident slots (`history <= 3`). Asking for `history: 8` causes 6/9 cache misses and 6× redundant GPU re-tracing per frame.

---

## 3. Ranked Optimization Opportunities

### Tier 1 — Low-Hanging Fruit (~4–5× faster clean renders, minimal architectural churn)

| # | Opportunity | Target Files | Est. Speedup | Effort | Notes / Tradeoffs |
|---|---|---|---|---|---|
| 1 | **Enable Linux OIDN (CUDA Tensor Cores + CPU fallback)** | `src/linux/trace/integrate_render.h`, new `src/linux/trace/oidn.c`, `scripts/install-oidn.sh` | **~2.5–3.5×** on clean renders | Low (1–2 days) | `dlopen("libOpenImageDenoise.so")` + `OIDN_DEVICE_TYPE_CUDA` (fallback `DEFAULT`/CPU). 720p denoises in ~15–40 ms on RTX 3070 Tensor Cores; eliminates need for 48 spp + Temporal3D + CPU A-Trous. Highest ROI single change. |
| 2 | **Front-to-back ordered stack BVH + fast triangle test in WGSL** | `src/linux/trace/gpu/hit.wgsl.inc`, `src/linux/trace/bvh.c`, `src/linux/trace/gpu/packet.c` | **~1.4–1.8×** on raw tracing | Medium (2–4 days) | Replace stackless rope left-first traversal with a small private stack (`array<u32, 24>`) ordering near-child first using slab `tmin`. Also simplify triangle intersection / avoid `triPlaneT` fallback except on extreme aspect ratios, and cache/simplify moving-instance inverse matrices. Keep deterministic tie-breaking. |
| 3 | **Persist TDR pacer across frames + double-buffer strip readback** | `src/linux/trace/gpu/dispatch.c`, `src/linux/trace/gpu/tile_policy.h` | **~1.15–1.3×** | Low (1 day) | Store converged `(rows, spp)` in `SharedCache` keyed by adapter/resolution instead of resetting to `8 rows × 1 spp` every frame; raise discrete-GPU `PT_BATCH_TARGET_MS` (e.g. 500–750 ms on Linux NVIDIA where no 2s Windows TDR applies) or submit asynchronously while unpacking the previous strip. |
| 4 | **Move A-Trous denoiser & `CinemaGrade` onto GPU compute** | `src/linux/trace/filter.c`, `src/linux/display.wgsl.inc` | **~1.15–1.25×** | Medium (2–3 days) | Eliminates the ~250–300 ms/frame GPU-at-0% stall and shrinks PCIe readback from 96 B/px (`Pixel` × 2 planes) down to 4 B/px (`BGRA8`) for display/NVENC. (Partially superseded on the denoise side if OIDN CUDA runs directly on GPU buffers.) |
| 5 | **Configurable `Temporal3D` cache budget** | `src/linux/trace/history.c` | Up to **6×** when `history > 3` | Trivial (1 hour) | Allow env/auto scaling above `512 MiB` (e.g., 2–4 GiB on 32 GiB hosts) so `history: 8` doesn't thrash. |

**Combined Tier 1 impact:** Clean 144-frame `morning_walk` drops from **9m 39s → ~1m 45s – 2m 15s (~4.5–5.5× faster)** while staying inside `wgpu`.

---

### Tier 2 — True 10–15× Unlock (Hardware Parity with MetalRT, Beating M4 Pro by ~5×)

| # | Opportunity | Target Files | Est. Speedup | Effort | Notes / Tradeoffs |
|---|---|---|---|---|---|
| 6 | **Native Vulkan `VK_KHR_ray_query` + `VK_KHR_acceleration_structure` backend** | New `src/linux/trace/vk/` (parallel to `src/linux/trace/gpu/`), selected when adapter exposes `VK_KHR_ray_query` | **~4–8×** on raw tracing (**10–15×** combined with OIDN CUDA) | High (1–2 weeks) | Lights up all 46 Ampere RT Cores for hardware BLAS/TLAS traversal and ray-triangle intersection, mirroring macOS MetalRT (`MTLAccelerationStructure` + cached static BLAS + per-frame TLAS rebuild). Compiles existing shader math via `glslc`/SPIR-V (or Naga WGSL→SPIR-V + `OpRayQuery*`). Also enables CUDA-Vulkan external memory interop so OIDN CUDA denoises directly in VRAM with zero CPU round-trip! |
| 7 | **Wavefront path tracing (split megakernel into ray-sorted queues)** | `src/linux/trace/gpu/path.wgsl.inc` or new Vulkan `vk/` kernels | **~1.5–2×** on top of #6 (or #2) | High (1–2 weeks) | Separates primary/extension ray intersection, shadow ray intersection, and material shading (diffuse vs glossy) to slash register pressure and warp divergence across bounces, pushing RTX 3070 from ~92 W toward full 200+ W saturation. |
| 8 | **Zero-copy GPU encode (Vulkan Video or CUDA-interop NVENC)** | `src/host/encode/encode_ffmpeg.blood`, `src/linux/` | **~1.05–1.1×** (larger win at 1080p60/4K) | Medium | Eliminates CPU readback + FFmpeg stdin pipe for final `BGRA8` frames. Low priority until tracing drops below ~100 ms/frame. |

---

## 4. Recommended Phased Roadmap & Verification Plan

### Phase 1 (Quickest 3–4× win for real workflows — start here)
1. **Add Linux OIDN support (`BLOODSHOT_DENOISE=oidn`)** via `dlopen` (`libOpenImageDenoise.so`) with `OIDN_DEVICE_TYPE_CUDA` (and CPU fallback), mirroring `src/mac/`'s OIDN lifecycle (`oidn_init_ms` once per process, `oidn_exec_ms` per frame). Update `scripts/install-oidn.sh` to support Linux x86-64 official OIDN tarballs.
2. **Persist the `wgpu` TDR pacer across frames** in `SharedCache` and allow double-buffered strip readback in `src/linux/trace/gpu/dispatch.c`.

### Phase 2 (Pure-WGSL speedup for all Vulkan GPUs, including non-RT cards)
3. **Replace stackless rope BVH with near-first stack traversal** in `src/linux/trace/gpu/hit.wgsl.inc` (keeping bit-exact tie-breaking tests passing) and hoist/simplify moving-instance transforms.

### Phase 3 (10–15× RTX 3070 hardware ceiling)
4. **Add a native Vulkan `VK_KHR_ray_query` tracer (`BLOODSHOT_TRACE=vkrt` / `auto` preference)** sharing the exact scene packet ABI (`Scene`/`World`/`Material`), reusing cached static BLASes across frames, and passing Vulkan external-memory device buffers directly into OIDN CUDA.
5. *(Optional)* Refactor shading into wavefront queues once hardware intersection is no longer the dominant stage.

### Verification & Benchmarking Protocol
- **Determinism & correctness gate:** `./scripts/bloodshot test --only src/host/tests/pathtrace_*` and `./scripts/bloodshot verify morning_walk` must remain `CLEAN`. Compare `BLOODSHOT_TRACE=wgpu` vs `BLOODSHOT_TRACE=cpu` and new backend with `./scripts/bloodshot diff` (PSNR / max ΔE) on `celadon` and `morning_walk` `f44`/`f92`.
- **Repeatable benchmark:**
  - Warm 10-frame slice (`f40..f50`) + full 144-frame `morning_walk` (1280×720 @ 24 fps, 24 spp + OIDN) with `BLOODSHOT_GPU_INFO=1` and `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw -lms 250`.
  - Track: `ms/frame` (split into BVH/TLAS, trace, denoise, readback/grade/encode), average board power (target rising from ~92 W → 170–210 W), and `pct_zero` GPU idle time (target < 2%).
