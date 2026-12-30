// GPU-resident temporal history cache, reprojection, and OIDN f16 packing.
#pragma once
#include "packet.h"
#include "../history.h"

typedef struct GpuSlotTarget {
  Storage *raw;
  Storage *guide;
  Storage *status;
  Storage *pack_params;
  WGPUComputePipeline pack_raw;
} GpuSlotTarget;

#pragma GCC visibility push(hidden)
const char *pt_gpu_record_slot(Scene *s,Exposure *e,const GpuSlotTarget *dst,bool *supported);
const char *pt_gpu_temporal(Scene *s,Exposure *e,bool *handled);
void pt_temporal_release(struct GpuTemporal *t);
#pragma GCC visibility pop
