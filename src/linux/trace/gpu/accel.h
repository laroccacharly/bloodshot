// Hardware ray-query acceleration structure cache (BLAS per mesh, TLAS per
// exposure) for wgpu-native with VK_KHR_ray_query support.
#pragma once
#include "packet.h"

#pragma GCC visibility push(hidden)

// Encoded mode tag for history cache keys (0=off, 1=auto/sliced, 2=exact).
unsigned pt_accel_mode(void);

// True when hardware ray queries are enabled and supported for this exposure.
bool pt_accel_eligible(const Compute *g, const World *w, const Layout *layout);

// Builds/reuses mesh BLASes and builds the exposure's static and optional
// sliced-mover TLASes, appending bindings 12..14 to `extra`.
const char *pt_accel_prepare(Compute *g, TraceBuffers *b, const World *w, Extras *extra,
                             unsigned *static_out, unsigned *mover_out, unsigned *slices_out);
void pt_accel_release(struct PtAccel *a);

#pragma GCC visibility pop
