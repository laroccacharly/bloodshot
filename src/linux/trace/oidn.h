// Opt-in GPU OpenImageDenoise (OIDN 2.x) CUDA runtime for Linux
// (BLOODSHOT_DENOISE=oidn). Dynamic dlopen avoids vendoring or link-time
// dependencies; Windows returns an explicit unsupported error.
#pragma once
#include "transport.h"

#pragma GCC visibility push(hidden)

// True only when BLOODSHOT_DENOISE is literally "oidn". Never loads any library.
bool pt_oidn_enabled(void);

// Denoises `e->output` (combining `e->glossy` when `e->has_glossy`) in place
// over `[e->roi_x, e->roi_x + e->roi_w) x [e->roi_y, e->roi_y + e->roi_h)`
// using `e->guide` albedo and normal buffers. Fails loudly if CUDA OIDN is
// unavailable rather than silently falling back to CPU denoising.
const char *pt_oidn_denoise(Exposure *e, bool mist, bool allow_bypass);
const char *pt_oidn_denoise_packed(Exposure *e, const void *color_f16, const void *albedo_f16,
                                   const void *normal_f16, const float *alpha_f32,
                                   const V4 *bypass_v4, bool allow_bypass);

#pragma GCC visibility pop
