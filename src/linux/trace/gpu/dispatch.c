// No adapter or shader entry depends on film identity. The packet selects
// work; explicit requests always return failures rather than CPU stand-ins.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "packet.h"
#include "accel.h"
#include "temporal.h"
#include "../history.h"
#include "tile_policy.h"
#include "denoise.h"
#include "shafts.h"
#include <stdatomic.h>
#include <stdio.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "../../../win/compat.h"
#else
#include <pthread.h>
#include <time.h>
#endif

static const char tables[]={
#embed "tables.wgsl.inc"
,0};
static const char pages[]={
#embed "pages.wgsl.inc"
,0};
static const char hearth[]={
#embed "plume.wgsl.inc"
,0};
static const char medium_wgsl[]={
#embed "medium.wgsl.inc"
,0};
static const char medium_stub[]={
#embed "medium_stub.wgsl.inc"
,0};
static const char sw_traverse[]={
#embed "sw_traverse.wgsl.inc"
,0};
static const char rq_traverse[]={
#embed "accel.wgsl.inc"
,0};
static const char kernels[]={
#embed "film.wgsl.inc"
,
#embed "hit.wgsl.inc"
,
#embed "detail.wgsl.inc"
,
#embed "texture.wgsl.inc"
,
#embed "air.wgsl.inc"
,
#embed "coat.wgsl.inc"
,
#embed "fiber.wgsl.inc"
,
#embed "fuzz.wgsl.inc"
,
#embed "closure.wgsl.inc"
,
#embed "corona.wgsl.inc"
,
#embed "stellar.wgsl.inc"
,
#embed "aperture.wgsl.inc"
,
#embed "light_tree.wgsl.inc"
,
#embed "light.wgsl.inc"
,
#embed "thermal.wgsl.inc"
,
#embed "pane.wgsl.inc"
,
#embed "reuse.wgsl.inc"
,
#embed "probes.wgsl.inc"
,
#embed "guide.wgsl.inc"
,
#embed "path.wgsl.inc"
,
#embed "trace.wgsl.inc"
,0};

#include "dispatch_cache.h"
// Monotonic wall clock used solely to size the next GPU submission under the
// OS watchdog. Never feeds sample indices, RNG, or pixel values.
static double now_ms(void) {
#ifdef _WIN32
  LARGE_INTEGER freq,counter;
  return (QueryPerformanceFrequency(&freq) && freq.QuadPart>0 && QueryPerformanceCounter(&counter))
      ? ((double)counter.QuadPart/(double)freq.QuadPart)*1000.0 : NAN;
#else
  struct timespec ts;
  return clock_gettime(CLOCK_MONOTONIC,&ts)==0 ? (double)ts.tv_sec*1000.0+(double)ts.tv_nsec*1e-6 : NAN;
#endif
}
static bool flush_batch(Compute *g,WGPUCommandEncoder *enc) {
  WGPUCommandBuffer cb=wgpuCommandEncoderFinish(*enc,NULL);
  wgpuCommandEncoderRelease(*enc); *enc=NULL;
  if (!cb) return false;
  wgpuQueueSubmit(g->queue,1,&cb);
  wgpuCommandBufferRelease(cb);
  wgpuDevicePoll(g->device,true,NULL);
  if (g->instance) wgpuInstanceProcessEvents(g->instance);
  bool ok=bs_pop(g); bs_push(g);
  if (!ok) return false;
  return (*enc=wgpuDeviceCreateCommandEncoder(g->device,NULL))!=NULL;
}
static const char *report_incomplete_tile(Compute *g,unsigned tile_y,unsigned width,
                                          size_t local_idx,uint32_t samples,unsigned count) {
  // Drain pending callbacks so device loss or a late driver error is not
  // masked as an incomplete tile.
  wgpuDevicePoll(g->device,true,NULL);
  if (g->instance) wgpuInstanceProcessEvents(g->instance);
  bs_push(g);
  if (!bs_pop(g) || g->error[0]) return PT_WGPU_DISPATCH_FAILED;
  static _Thread_local char tile_err[256];
  pt_format_incomplete_tile(tile_err,sizeof tile_err,tile_y,width,local_idx,samples,count);
  return tile_err;
}
typedef struct {
  const Pixel *out;
  Exposure *e;
  size_t size,offset,media_plane;
  unsigned y0,rows,count;
  bool split,media;
  atomic_size_t bad_j;
} UnpackJob;
static void unpack_row(void *ctx,unsigned r) {
  UnpackJob *u=ctx;
  Exposure *e=u->e;
  unsigned w=e->width;
  size_t row_off=(size_t)r*w;
  for (unsigned x=0;x<w;x++) {
    size_t j=row_off+x;
    const Pixel *p=u->out+j;
    if (!p->samples || p->samples>u->count) {
      size_t prev=atomic_load_explicit(&u->bad_j,memory_order_relaxed);
      while (j<prev && !atomic_compare_exchange_weak_explicit(&u->bad_j,&prev,j,memory_order_relaxed,memory_order_relaxed)) {}
      return;
    }
    if (u->split) {
      if (e->glossy) { e->output[u->offset+j]=p->total; e->glossy[u->offset+j]=u->out[u->size+j].total; }
      else e->output[u->offset+j]=p->total+u->out[u->size+j].total;
    } else e->output[u->offset+j]=p->total;
    if (u->media) {
      const Pixel *mp=u->out+u->media_plane*u->size+j;
      e->media[u->offset+j]=(PtMedia){mp->total.xyz,mp->normal_z.xyz,mp->tint_rough.xyz};
    }
    if (e->budget) {
      Guide *guide=e->guide+u->offset+j;
      if (guide->id!=p->id) { guide->id=UINT32_MAX-1; guide->tint=rgb(1); }
    } else if (e->guide) e->guide[u->offset+j]=(Guide){.normal=p->normal_z.xyz,.tint=p->tint_rough.xyz,
                 .local=rgb(0),.z=p->normal_z.w,.rough=p->tint_rough.w,.id=p->id,.second=p->second};
  }
}
// A guide strip fits the same staging buffers as one path plane.
typedef struct {
  V4 normal_z,tint_rough,local_second,echo_visibility,displacement_flux;
  uint32_t id,subject,kind,valid;
} GuidePixel;
static_assert(sizeof(GuidePixel)==sizeof(Pixel));
typedef struct {
  const GuidePixel *out;
  Slot *slot;
  unsigned width,origin,draws;
  atomic_bool failed;
} GuideJob;
static void unpack_guides(void *ctx,unsigned y) {
  GuideJob *job=ctx;
  size_t start=(size_t)(job->origin+y)*job->width;
  for (unsigned x=0;x<job->width;x++) {
    const GuidePixel *p=job->out+(size_t)y*job->width+x;
    // Both IDs can be dereferenced by reprojection, even on a later tick.
    if (p->valid!=1 || (p->id!=Gap && p->id>=job->draws) ||
        (p->subject!=Gap && p->subject>=job->draws) || p->kind>Transmit) {
      atomic_store_explicit(&job->failed,true,memory_order_relaxed);
      return;
    }
    job->slot->guide[start+x]=(Guide){.normal=p->normal_z.xyz,.z=p->normal_z.w,
      .tint=p->tint_rough.xyz,.rough=p->tint_rough.w,.local=p->local_second.xyz,.second=p->local_second.w,.id=p->id};
    job->slot->echo[start+x]=(Echo){.local=p->echo_visibility.xyz,.visibility=p->echo_visibility.w,
      .displacement=p->displacement_flux.xyz,.flux=p->displacement_flux.w,.target=p->subject,.kind=p->kind};
  }
}
static bool guide_supported(const Exposure *e,uint64_t key) {
  const World *w=e->world;
  if (!e->slot || (key&(Paged|FireOn|AlphaOn|MediumOn)) || w->light_tree || w->bank->deform || w->bank->grooms) return false;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=&w->objects[i];
    if (o->mask && (o->canopy || (w->bank->meshes[o->mesh].span.count&MotionBit))) return false;
  }
  return true;
}
static bool trace_guides(Compute *g,TraceBuffers *b,WGPUComputePipeline pipe,Batch packet,
                         const Binding *args,const Extras *extra,Slot *slot,const GpuSlotTarget *dst) {
  unsigned rows=packet.rows;
  // Use the exact host camera frame that will project this slot on future ticks.
  Lens l=slot->lens;
  packet.guide_eye_slope=(V4){l.eye.x,l.eye.y,l.eye.z,l.slope};
  packet.guide_right.xyz=l.right;
  packet.guide_up.xyz=l.up;
  packet.guide_forward.xyz=l.fwd;
  for (unsigned y=0;y<packet.height;y+=rows) {
    packet.origin=y;
    packet.rows=lo(rows,packet.height-y);
    size_t bytes=(size_t)packet.width*packet.rows*sizeof(GuidePixel);
    bs_push(g);
    wgpuQueueWriteBuffer(g->queue,b->batch.handle,0,&packet,sizeof packet);
    WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    if (enc) wgpuCommandEncoderClearBuffer(enc,b->result.handle,0,bytes);
    if (dst) {
      bool ok=enc && bs_dispatch_inputs(g,enc,pipe,args,0xff,extra,(packet.width+7)/8,(packet.rows+7)/8,1);
      if (ok) wgpuCommandEncoderCopyBufferToBuffer(enc,b->result.handle,0,dst->guide->handle,
                                                   (size_t)y*packet.width*sizeof(GuidePixel),bytes);
      WGPUCommandBuffer cb=ok ? wgpuCommandEncoderFinish(enc,NULL) : NULL;
      if (enc) wgpuCommandEncoderRelease(enc);
      if (cb) { wgpuQueueSubmit(g->queue,1,&cb); wgpuCommandBufferRelease(cb); } else ok=false;
      if (!bs_pop(g) || !ok) return false;
      continue;
    }
    const GuidePixel *out=NULL;
    if (enc && bs_dispatch_inputs(g,enc,pipe,args,0xff,extra,(packet.width+7)/8,(packet.rows+7)/8,1))
      out=bs_read_mapped(g,enc,b->result,b->read,bytes);
    if (enc) wgpuCommandEncoderRelease(enc);
    if (!bs_pop(g) || !out) {
      if (out) wgpuBufferUnmap(b->read.handle);
      return false;
    }
    GuideJob job={.out=out,.slot=slot,.width=packet.width,.origin=y,.draws=packet.draws};
    bs_rows(packet.rows,unpack_guides,&job);
    wgpuBufferUnmap(b->read.handle);
    if (atomic_load_explicit(&job.failed,memory_order_relaxed)) return false;
  }
  return true;
}
static const char *trace(Compute *g,TraceBuffers *b,uint64_t key,Exposure *e,
                         const Layout *layout,bool reveal_active,const GpuSlotTarget *dst) {
  const float *c=e->world->c;
  unsigned passes=(unsigned)c[BS_CAM_PROBE_ITERS];
  SharedCache *sc=cache_get(g->device);
  bool guide=guide_supported(e,key);
  Kernels *psos=sc ? compile(g,sc,key,c[BS_CAM_DI_CANDIDATES] && (e->world->light_count || e->world->dome),passes>0,guide) : NULL;
  if (!psos) return "cannot initialize wgpu tracer";
  const bool log_info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
  double t_pack0=log_info ? now_ms() : 0.0;
  Batch packet={.width=e->width,.height=e->height,.mode=e->control,.panes=e->world->panes};
  bs_push(g);
  const char *err=pt_pack(g,b,e->world,layout,&packet);
  if (!bs_pop(g)) {
    b->bank_version=b->maps_version=0;
    return "cannot upload wgpu trace tables";
  }
  if (err) return err;
  double pack_ms=log_info ? now_ms()-t_pack0 : 0.0;
  double seed_ms=0.0,path_ms=0.0,read_ms=0.0,unpack_ms=0.0;
  unsigned count=(unsigned)e->world->c[BS_CAM_SPP];
  const World *w=e->world;
  if (c[BS_CAM_HISTORY_COUNT] || w->stellar) count=hi(count,c[BS_CAM_EDGE_BUDGET]);
  if (w->orbit) count=hi(count,64);
  packet.orbit=w->orbit ? (uint32_t)(w->orbit-w->objects) : UINT32_MAX;
  packet.draws=w->count;
  packet.stellar=w->stellar;
  packet.count=count;
  bool split=c[BS_CAM_DENOISE_PASSES]!=0 && e->glossy!=NULL;
  if (c[BS_CAM_DENOISE_PASSES]!=0 && !split) packet.mode|=NoSplit;
  bool media=e->media!=NULL;
  size_t media_plane=split ? 2 : 1;
  size_t planes=media_plane+(media ? 1 : 0);
  // Bound the command workload as well as storage. A chunk resumes the
  // exact previous sums in increasing Sobol order, independent of tiling.
  unsigned max_rows=0,max_group=0;
  bool integrated=pt_adapter_is_integrated(g->adapter);
  pt_tile_budget(e->width,layout->rows,integrated,&max_rows,&max_group);
  if ((key&RqOn) && !integrated && !g->software) {
    max_group=32u;
    // Grow strip height up to full frame (for GPU-resident temporal slots) or
    // half frame while keeping both aux and pixel result bindings <= 128 MiB.
    unsigned want=dst ? e->height : (e->height+1u)/2u;
    if (want>=PT_BATCH_ROW_ALIGN) want=(want+PT_BATCH_ROW_ALIGN-1u)&~(PT_BATCH_ROW_ALIGN-1u);
    if (want>e->height) want=e->height;
    if (want>max_rows) {
      while (want>max_rows) {
        Batch test=packet;
        test.rows=want;
        test.origin=lo(6,e->height-want);
        size_t res_bytes=(size_t)want*e->width*planes*sizeof(Pixel);
        if (pt_tile(e,&test)<=BS_STORAGE_LIMIT && res_bytes<=BS_STORAGE_LIMIT) { max_rows=want; break; }
        unsigned half=(want/2u)&~(PT_BATCH_ROW_ALIGN-1u);
        want=half>max_rows ? half : max_rows;
      }
    }
  }
  unsigned cap_spp=count && count<max_group ? count : max_group;
  PtBatchPacer pacer;
  pt_pacer_init(&pacer,e->width,max_rows,cap_spp,g->software);
  if (pacer.adaptive && !integrated) {
    if (sc->pace_w==e->width && sc->pace_max_rows==max_rows &&
        sc->pace_max_spp==cap_spp && sc->pace_key==key &&
        sc->pace_rows>=pacer.min_rows && sc->pace_spp>=1u) {
      pacer.rows=sc->pace_rows<pacer.max_rows ? sc->pace_rows : pacer.max_rows;
      pacer.spp=sc->pace_spp<pacer.max_spp ? sc->pace_spp : pacer.max_spp;
    } else if (key&RqOn) {
      // Hardware ray-query batches are ~5-8x faster; start with a larger safe probe.
      unsigned rq_rows=pt_align_rows(pacer.max_rows/2u,pacer.min_rows,pacer.max_rows);
      unsigned rq_spp=cap_spp>=16u ? 16u : cap_spp;
      if (rq_rows>pacer.rows) pacer.rows=rq_rows;
      if (rq_spp>pacer.spp) pacer.spp=rq_spp;
    }
  }
  // Reserve a full interior tile including both halos before writing the
  // probe lattice: a later reallocation would discard the first tile's bake.
  packet.rows=max_rows;
  packet.origin=lo(6,e->height-max_rows);
  size_t full=pt_tile(e,&packet);
  if (!bs_reserve(g,&b->aux,full,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu path fields";
  Extras extra={0};
  err=pt_volume(g,b,w,&packet,&extra);
  if (err) return err;
  double accel_ms=0.0;
  unsigned rq_static=0,rq_movers=0,rq_slices=0;
  if (key&RqOn) {
    double ta0=log_info ? now_ms() : 0.0;
    err=pt_accel_prepare(g,b,w,&extra,&rq_static,&rq_movers,&rq_slices);
    if (err) return err;
    if (log_info) accel_ms=now_ms()-ta0;
  }
  WGPULimits limits=WGPU_LIMITS_INIT;
  bool have_limits=wgpuDeviceGetLimits(g->device,&limits)==WGPUStatus_Success;
  uint32_t ubo_align=have_limits ? limits.minUniformBufferOffsetAlignment : 0u;
  unsigned denoise_passes=(unsigned)c[BS_CAM_DENOISE_PASSES];
  bool gpu_denoise=split && pt_denoise_eligible(e,count,&limits,have_limits);
  unsigned shaft_lamps=pt_shafts_active_lamps(w);
  bool gpu_shafts=shaft_lamps>0u && pt_shafts_eligible(e,&limits,have_limits,layout->paged);
  bool shafts_in_place=gpu_shafts && gpu_denoise && !media;
  const char *aov_dir=getenv("BLOODSHOT_AOV_DIR");
  bool has_aov=aov_dir && aov_dir[0]!='\0';
  // Keep raw strip readback only when AOVs, PassReveal3D, media, or CPU
  // filtering actually consume host-side guides or pre-denoise lobes.
  bool need_host_raw=!gpu_denoise || has_aov || reveal_active || media;
  bool defer_out=gpu_denoise && has_aov;
  size_t n=(size_t)max_rows*e->width*planes*sizeof(Pixel);
  size_t frame_bytes=(size_t)e->width*e->height*sizeof(V4);
  size_t read_bytes=need_host_raw ? ((gpu_denoise || gpu_shafts) && frame_bytes>n ? frame_bytes : n) : frame_bytes;
  if (!bs_reserve(g,&b->result,n,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&b->read,read_bytes,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu path pixels";
  if (gpu_denoise) {
    err=pt_denoise_prepare(g,&sc->denoise,e,denoise_passes,ubo_align,defer_out);
    if (err) return err;
  }
  PtShaftsPipe *shaft_pipe=NULL;
  if (gpu_shafts) {
    unsigned skey=(key&(MapsOn|GlassOn|PaneOn|LocalOn|AlphaOn|DispersionOn|PrioOn|Paged))|
                  ((key&AlphaOn) ? (key&PaintOn) : 0u)|AirOn;
    err=pt_shafts_prepare(g,&sc->shafts,e,shafts_in_place,skey,wgsl_flags,
                          sizeof wgsl_flags/sizeof wgsl_flags[0],
                          layout->paged ? pages : tables,kernels,sizeof kernels-1u,&shaft_pipe);
    if (err) return err;
  }
  size_t batch_stride=pt_batch_stride(sizeof(Batch),ubo_align);
  // Slot 0 holds the DI seed packet and each sequentially drained path batch;
  // slots 1..passes hold the probe-bake iterations recorded in one submission.
  size_t slots=1u+(size_t)passes;
  if (!batch_stride || slots>SIZE_MAX/batch_stride) return "cannot allocate wgpu batch uniforms";
  size_t batch_bytes=slots*batch_stride;
  if (!bs_reserve(g,&b->batch,batch_bytes,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst))
    return "cannot allocate wgpu batch uniforms";
  bool upload_budget=e->budget && (c[BS_CAM_OPAQUE_SPP]>0.f || c[BS_CAM_EDGE_BUDGET]>0.f || w->stellar);
  Pixel *budgets=upload_budget ? calloc((size_t)max_rows*e->width,sizeof(Pixel)) : NULL;
  uint8_t *batch=passes ? calloc(passes,batch_stride) : NULL;
  if ((upload_budget && !budgets) || (passes && !batch)) {
    free(budgets); free(batch);
    return "cannot allocate wgpu upload";
  }
  unsigned mask=0x1ff;
  if (layout->paged) {
    WGPUTextureView views[]={b->nodes.view,b->indices.view,b->vertices.view,b->atlas.view};
    for (unsigned j=0;j<4;j++) {
      WGPUBindGroupEntry entry=WGPU_BIND_GROUP_ENTRY_INIT;
      entry.binding=2+j;
      entry.textureView=views[j];
      mask&=~(1u<<entry.binding);
      extra.entries[extra.count++]=entry;
    }
  }
  Binding args[]={{b->batch,0},{b->objects,0},{b->nodes.buffer,0},{b->indices.buffer,0},
                  {b->vertices.buffer,0},{b->atlas.buffer,0},{sc->tables,0},{b->result,0},{b->aux,0}};
  if (e->slot) {
    double start=log_info ? now_ms() : 0.;
    if (guide && !trace_guides(g,b,psos->guide,packet,args,&extra,e->slot,dst)) {
      free(budgets); free(batch);
      return PT_WGPU_DISPATCH_FAILED;
    }
    if (!dst) pt_guides(e,guide);
    if (log_info) e->guide_ms=now_ms()-start;
  }
  unsigned strips=0,batches=0;
  unsigned seen_min_rows=0,seen_max_rows=0,seen_min_spp=0,seen_max_spp=0;
  double peak_ms=0.0;
  size_t readback_bytes=0;
  uint32_t dn_status[4]={UINT32_MAX,0u,0u,0u};
  for (unsigned y=0;y<e->height;) {
    packet.rows=pt_pacer_begin_strip(&pacer,e->height-y);
    packet.origin=y;
    if (pt_tile(e,&packet)>full) { err="invalid wgpu reservoir halo"; break; }
    size_t size=(size_t)e->width*packet.rows;
    size_t offset=(size_t)y*e->width;
    bs_push(g);
    if (e->backdrop) {
      wgpuQueueWriteBuffer(g->queue,b->aux.handle,(size_t)packet.backdrop*sizeof(V4),e->backdrop+4ull*offset,
                           size*sizeof(V4));
    }
    if (!y && passes) {
      for (unsigned j=0;j<passes;j++) {
        packet.iteration=j;
        memcpy(batch+(size_t)j*batch_stride,&packet,sizeof(Batch));
      }
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,batch_stride,batch,(size_t)passes*batch_stride);
    }
    if (packet.di_fields) {
      packet.first=0;
      packet.end=pt_pacer_next_spp(&pacer,count);
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,0,&packet,sizeof(Batch));
    }
    const Pixel *out=NULL;
    if (upload_budget) {
      for (size_t i=0;i<size;i++)
        budgets[i].samples=e->budget[offset+i];
      wgpuQueueWriteBuffer(g->queue,b->result.handle,0,budgets,size*sizeof(Pixel));
    }
    WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    bool ok=enc!=NULL;
    // Zero the primary plane so a silently dropped or killed dispatch on a
    // later strip reads back samples==0 instead of recycling the prior strip.
    if (ok && !upload_budget)
      wgpuCommandEncoderClearBuffer(enc,b->result.handle,0,size*sizeof(Pixel));
    // Each compute pass ends before the next reads its immutable result.
    // Prepasses don't bind the path output (binding 7).
    unsigned input_mask=mask&~(1u<<7);
    if (!y) for (unsigned j=0;ok && j<passes;j++) {
      args[0].offset=(1u+(size_t)j)*batch_stride;
      args[0].storage.size=args[0].offset+sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->bake,args,input_mask,&extra,((unsigned)c[BS_CAM_PROBE_W]+3)/4,
                          ((unsigned)c[BS_CAM_PROBE_H]+3)/4,((unsigned)c[BS_CAM_PROBE_D]+3)/4);
    }
    if (ok && packet.di_fields) {
      args[0].offset=0;
      args[0].storage.size=sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->seed,args,input_mask,&extra,(e->width+7)/8,(packet.di_rows+7)/8,1);
    }
    if (ok && count && !y && passes) {
      double ts0=log_info ? now_ms() : 0.0;
      ok=flush_batch(g,&enc);
      if (log_info) seed_ms+=now_ms()-ts0;
    }
    for (unsigned first=0;ok && first<count;) {
      unsigned step=pt_pacer_next_spp(&pacer,count-first);
      packet.first=first;
      packet.end=first+step;
      // Each path batch runs in its own drained submission, so slot 0 is idle.
      wgpuQueueWriteBuffer(g->queue,b->batch.handle,0,&packet,sizeof(Batch));
      args[0].offset=0;
      args[0].storage.size=sizeof(Batch);
      ok=bs_dispatch_inputs(g,enc,psos->path,args,mask,&extra,(e->width+7)/8,(packet.rows+7)/8,1);
      if (!ok) break;
      double t0=(pacer.adaptive || log_info) ? now_ms() : 0.0;
      bool polled=true;
      if (packet.end<count) ok=flush_batch(g,&enc);
      else if (dst) {
        uint32_t pr[8]={e->width,packet.rows,y,count,packet.draws,0,0,0};
        wgpuQueueWriteBuffer(g->queue,dst->pack_params->handle,0,pr,sizeof pr);
        Binding pa[5]={{*dst->pack_params,0},{b->result,0},{*dst->raw,0},{*dst->guide,0},{*dst->status,0}};
        ok=bs_dispatch(g,enc,dst->pack_raw,pa,5,(e->width+7)/8,(packet.rows+7)/8,1);
        if (ok) {
          WGPUCommandBuffer cb=wgpuCommandEncoderFinish(enc,NULL);
          wgpuCommandEncoderRelease(enc); enc=NULL;
          if (cb) {
            wgpuQueueSubmit(g->queue,1,&cb);
            wgpuCommandBufferRelease(cb);
            polled=y+packet.rows<e->height || (pacer.adaptive && (pacer.rows<pacer.max_rows || pacer.spp<pacer.max_spp));
            if (polled) {
              wgpuDevicePoll(g->device,true,NULL);
              if (g->instance) wgpuInstanceProcessEvents(g->instance);
            }
          } else ok=false;
        }
      } else if (gpu_denoise) {
        ok=pt_denoise_pack(g,enc,&sc->denoise,b->result,e->width,packet.rows,y,count);
        if (ok) {
          if (need_host_raw) {
            size_t rb=size*planes*sizeof(Pixel);
            ok=(out=bs_read_mapped(g,enc,b->result,b->read,rb))!=NULL;
            readback_bytes+=rb;
          } else if (y+packet.rows>=e->height) {
            ok=bs_read(g,enc,sc->denoise.status,sc->denoise.status_read,dn_status,sizeof dn_status);
            readback_bytes+=sizeof dn_status;
          } else ok=flush_batch(g,&enc);
        }
      } else {
        size_t rb=size*planes*sizeof(Pixel);
        ok=(out=bs_read_mapped(g,enc,b->result,b->read,rb))!=NULL;
        readback_bytes+=rb;
      }
      if (ok && polled && (pacer.adaptive || log_info)) {
        double dt=now_ms()-t0;
        if (log_info && isfinite(dt)) {
          if (packet.end<count) path_ms+=dt;
          else read_ms+=dt;
        }
        if (pacer.adaptive) {
          if (isfinite(dt) && dt>peak_ms) peak_ms=dt;
          pt_pacer_record(&pacer,packet.rows,step,dt);
        }
      }
      if (!seen_min_spp || step<seen_min_spp) seen_min_spp=step;
      if (step>seen_max_spp) seen_max_spp=step;
      batches++;
      first=packet.end;
    }
    if (ok && !count && !dst) {
      double tr0=log_info ? now_ms() : 0.0;
      size_t rb=size*planes*sizeof(Pixel);
      ok=(out=bs_read_mapped(g,enc,b->result,b->read,rb))!=NULL;
      readback_bytes+=rb;
      if (log_info) read_ms+=now_ms()-tr0;
    }
    if (enc) wgpuCommandEncoderRelease(enc);
    if (!bs_pop(g) || !ok || (need_host_raw && !dst && !out)) {
      if (out) wgpuBufferUnmap(b->read.handle);
      err=PT_WGPU_DISPATCH_FAILED; break;
    }
    if (need_host_raw && !dst) {
      double tu0=log_info ? now_ms() : 0.0;
      UnpackJob uj={
        .out=out,.e=e,.size=size,.offset=offset,.media_plane=media_plane,
        .y0=y,.rows=packet.rows,.count=count,.split=split,.media=media,.bad_j=SIZE_MAX,
      };
      if (size>=32768u && packet.rows>=4u) bs_rows(packet.rows,unpack_row,&uj);
      else for (unsigned r=0;r<packet.rows;r++) unpack_row(&uj,r);
      size_t bad=atomic_load_explicit(&uj.bad_j,memory_order_relaxed);
      if (bad!=SIZE_MAX) err=report_incomplete_tile(g,y,e->width,bad,out[bad].samples,count);
      wgpuBufferUnmap(b->read.handle);
      if (log_info) unpack_ms+=now_ms()-tu0;
    }
    if (err) break;
    if (!seen_min_rows || packet.rows<seen_min_rows) seen_min_rows=packet.rows;
    if (packet.rows>seen_max_rows) seen_max_rows=packet.rows;
    strips++;
    y+=packet.rows;
  }
  if (!err && pacer.adaptive && !integrated) {
    sc->pace_w=e->width; sc->pace_max_rows=max_rows; sc->pace_max_spp=cap_spp; sc->pace_key=key;
    sc->pace_rows=pacer.rows; sc->pace_spp=pacer.spp;
  }
  if (!err && gpu_denoise) {
    if (!need_host_raw) {
      if (dn_status[0]!=UINT32_MAX) {
        size_t base=(size_t)dn_status[1]*e->width;
        size_t local=(size_t)dn_status[0]>=base ? (size_t)dn_status[0]-base : 0u;
        err=report_incomplete_tile(g,dn_status[1],e->width,local,dn_status[2],count);
      } else if (dn_status[3]!=strips) {
        err=PT_WGPU_DISPATCH_FAILED;
      }
    }
    if (!err) {
      V4 *dn_dst=defer_out ? sc->denoise.deferred : e->output;
      err=pt_denoise_run(g,&sc->denoise,b->read,e,denoise_passes,ubo_align,shafts_in_place ? NULL : dn_dst);
      if (!err && !shafts_in_place) {
        readback_bytes+=frame_bytes;
        if (defer_out) e->denoised_out=dn_dst;
        else e->denoised=true;
      }
    }
  }
  if (!err && gpu_shafts) {
    Storage target=shafts_in_place ? sc->denoise.diff[denoise_passes&1u] : sc->shafts.out;
    V4 *sdst=shafts_in_place ? (defer_out ? sc->denoise.deferred : e->output) : sc->shafts.deferred;
    err=pt_shafts_run(g,&sc->shafts,shaft_pipe,b,&packet,e,layout->paged,shaft_lamps,target,shafts_in_place,sdst);
    if (!err) {
      readback_bytes+=frame_bytes;
      if (shafts_in_place) {
        if (defer_out) e->denoised_out=sdst;
        else e->denoised=true;
        e->shafts_done=true;
      } else e->shafts_out=sdst;
    }
  }
  if (!err && split && e->glossy && !e->denoised) e->has_glossy=true;
  if (!err && log_info) {
    size_t table=b->nodes.capacity+b->indices.capacity+b->vertices.capacity+b->atlas.capacity;
    size_t allocated=sc->tables.size+b->batch.size+b->objects.size+b->result.size+b->read.size+b->aux.size+
                     pt_denoise_bytes(&sc->denoise)+pt_shafts_bytes(&sc->shafts);
    const Volume *v=&b->volume;
    size_t volume=8ull*v->width*v->height*v->depth;
    const char *dn_mode=gpu_denoise ? "gpu" : (split ? "cpu" : "off");
    const char *sh_mode=gpu_shafts ? "gpu" : (shaft_lamps ? "cpu" : "off");
    fprintf(stderr,"trace: wgpu %ux%u, %u spp, %u strips, %u batches (rows %u..%u, spp %u..%u, peak %.1f ms), "
            "pack=%.1f accel=%.1f seed=%.1f path=%.1f last+read=%.1f unpack=%.1f ms, "
            "rq=%u(s=%u,m=%u,sl=%u), guides=%s, variant=%llu, DI=%u grids=%u, denoise=%s, readback=%zu B, shafts=%s, buffers=%zu B, pages=%zu B, volume=%zu B, "
            "geometry write=%zu B, atlas write=%zu B\n",
            e->width,e->height,count,strips,batches,seen_min_rows,seen_max_rows,seen_min_spp,seen_max_spp,peak_ms,
            pack_ms,accel_ms,seed_ms,path_ms,read_ms,unpack_ms,
            (key&RqOn) ? 1u : 0u,rq_static,rq_movers,rq_slices,
            guide ? "gpu" : e->slot ? "cpu" : "path",(unsigned long long)key,packet.di_fields,passes,dn_mode,readback_bytes,sh_mode,allocated+(layout->paged ? 0 : table),
            layout->paged ? table : 0,volume,
            b->vertices.written+b->nodes.written+b->indices.written,b->atlas.written);
  }
  free(budgets); free(batch);
  return err;
}
static atomic_flag fallback_noted=ATOMIC_FLAG_INIT;
static void note_cpu_fallback(const char *reason,const char *detail) {
  if (getenv("BLOODSHOT_GPU_INFO")) {
    if (detail && detail[0]) fprintf(stderr,"trace: CPU (%s: %s)\n",reason,detail);
    else fprintf(stderr,"trace: CPU (%s)\n",reason);
    return;
  }
  if (atomic_flag_test_and_set_explicit(&fallback_noted,memory_order_relaxed)) return;
  if (detail && detail[0])
    fprintf(stderr,"trace: falling back to CPU (%s: %s); set BLOODSHOT_TRACE=cpu to silence or BLOODSHOT_GPU_INFO=1 for details\n",
            reason,detail);
  else
    fprintf(stderr,"trace: falling back to CPU (%s); set BLOODSHOT_TRACE=cpu to silence or BLOODSHOT_GPU_INFO=1 for details\n",
            reason);
}
static uint64_t build_gpu_key(Compute *g,const Exposure *e,const Layout *layout) {
  uint64_t key=capability(e);
  if (layout->paged) key|=Paged;
  if (!(e->control&Generic) && pt_accel_eligible(g,e->world,layout)) {
    key|=RqOn;
    for (unsigned j=0;j<e->world->count;j++) {
      const Object *o=e->world->objects+j;
      if (o->mask && o->moves && e->world->bank->meshes[o->mesh].tree.used) {
        key|=(pt_accel_mode()==2u) ? RqExact : RqSlices; break;
      }
    }
  }
  return key;
}
static TraceBuffers *ensure_trace_buffers(Scene *s) {
#ifndef _WIN32
  bs_compute_on_release(dispatch_release_tls);
#endif
  if (!s->device) {
    s->device=calloc(1,sizeof(TraceBuffers));
#ifndef _WIN32
    if (s->device) {
      BufNode *node=malloc(sizeof *node);
      if (node) { *node=(BufNode){.scene=s,.buf=s->device,.next=tls_bufs}; tls_bufs=node; }
    }
#endif
  }
  return s->device;
}
const char *pt_gpu_record_slot(Scene *s,Exposure *e,const GpuSlotTarget *dst,bool *supported) {
  *supported=false;
  Layout layout;
  if (pt_layout(e,&layout)!=NULL) return NULL;
  Compute *g=bs_compute();
  if (!g->device || g->software) return NULL;
  uint64_t key=build_gpu_key(g,e,&layout);
  if (!guide_supported(e,key) || (key&(SplitOn|MediaOn))) return NULL;
  if (!ensure_trace_buffers(s)) return "cannot allocate wgpu path state";
  *supported=true;
  const char *err=trace(g,s->device,key,e,&layout,false,dst);
  if (err && g->error[0]) { fprintf(stderr,"%s: %s\n",err,g->error); return g->error; }
  return err;
}
const char *pt_gpu(Scene *s,Exposure *e,bool *active) {
  const char *mode=getenv("BLOODSHOT_TRACE");
  *active=false;
  e->denoised=false;
  e->denoised_out=NULL;
  e->shafts_done=false;
  e->shafts_out=NULL;
  if (mode && !strcmp(mode,"cpu")) return NULL;
  bool force=mode && !strcmp(mode,"wgpu");
  bool vulkan=mode && !strcmp(mode,"vulkan");
  if (mode && !force && !vulkan && strcmp(mode,"auto")) return "BLOODSHOT_TRACE must be auto, vulkan, cpu or wgpu";
  if (!force) {
    const char *failure=pt_vulkan(s,e,vulkan);
    if (!failure) { *active=true; return NULL; }
    if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"trace: vulkan unavailable: %s\n",failure);
    if (vulkan) return failure;
  }
  Layout layout;
  const char *err=pt_layout(e,&layout);
  if (err) {
    if (force) { if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"trace: failed (%s)\n",err); return err; }
    note_cpu_fallback(err,NULL); return NULL;
  }
  Compute *g=bs_compute();
  if (!g->device || g->software) {
    if (!force) { note_cpu_fallback(!g->device ? "no hardware GPU adapter" : "software adapter",!g->device ? g->error : g->adapter); return NULL; }
    if (!g->device) return g->error;
  }
  uint64_t key=build_gpu_key(g,e,&layout);
  err=ensure_trace_buffers(s) ? trace(g,s->device,key,e,&layout,s->reveal.mode!=0u,NULL) : "cannot allocate wgpu path state";
  if (err && !force) {
    e->denoised=false; e->denoised_out=NULL;
    e->shafts_done=false; e->shafts_out=NULL;
    note_cpu_fallback(err,g->error);
    return NULL;
  }
  *active=!err;
  if (err && g->error[0]) { fprintf(stderr,"%s: %s\n",err,g->error); return g->error; }
  return err;
}
