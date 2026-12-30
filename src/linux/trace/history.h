// The history source is a non-recursive exposure at a particular tick, not
// the previous output. Visibility is independent of the jittered estimate.
#pragma once
#include "transport.h"

enum : uint32_t { Gap=UINT32_MAX, Mixed=UINT32_MAX-1, Diffuse=0, Mirror=1, Transmit=2 };
typedef struct {
  V local,displacement;
  unsigned target,kind;
  float visibility,flux;
} Echo;
typedef struct Slot {
  float *key;
  V4 *raw;
  Guide *guide;
  Echo *echo;
  Lens lens;
} Slot;
typedef struct {
  Pose pose;
  Axes normal_xform;
  bool same_basis;
} PriorObject;
typedef struct {
  Slot *slot;
  PriorObject *objects;
  float exposure,inv_h_slope,proj_scale;
  unsigned count;
} PriorView;
typedef struct {
  Exposure *e;
  Slot *current;
  const PriorView *priors;
  unsigned prior_count;
  float *mass;
  bool oidn,finalize,copy_guide,init_output;
} Merge;

#pragma GCC visibility push(hidden)
const char *pt_raw(Scene *s,Exposure *e);
const char *pt_temporal(Scene *s,Exposure *e,V4 *temp);
void pt_guides(Exposure *e,bool prepared);
void pt_merge_row(void *ctx,unsigned y);
#pragma GCC visibility pop
