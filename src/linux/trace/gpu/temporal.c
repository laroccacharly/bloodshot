// GPU-resident temporal history cache, multi-prior reprojection, and OIDN f16 packing.
// Eliminates per-frame 177 MB GuidePixel/Pixel readbacks and CPU DDR4 reprojection
// when CUDA OIDN is active on hardware Vulkan GPUs.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "temporal.h"
#include "accel.h"
#include "tile_policy.h"
#include "../oidn.h"
#include "../../../mac/temporal_packet.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <time.h>
#endif

#pragma GCC visibility push(hidden)

#ifdef _WIN32

const char *pt_gpu_temporal(Scene *s,Exposure *e,bool *handled) {
  (void)s; (void)e;
  if (handled) *handled=false;
  return NULL;
}
void pt_temporal_release(struct GpuTemporal *t) { (void)t; }

#else

static const char project_wgsl[]={
#embed "project.wgsl.inc"
,0};

static double gt_now_ms(void) {
  struct timespec ts;
  return clock_gettime(CLOCK_MONOTONIC,&ts)==0 ? (double)ts.tv_sec*1e3+(double)ts.tv_nsec*1e-6 : 0.0;
}

enum { GpuSlots=4, GpuMaxPriors=3 };

typedef struct {
  float *key;
  uint64_t used;
  Lens lens;
  Storage raw;
  Storage guide;
} GpuSlot;

typedef struct {
  V4 pose_x,pose_y,pose_z,pose_o;
  V4 nx,ny,nz;
} GpuPriorObj;
static_assert(sizeof(GpuPriorObj)==112);

typedef struct {
  uint32_t width,height,prior_count,obj_count;
  uint32_t single_bounce,pad0,pad1,pad2;
  float gamma,pad3,pad4,pad5;
  V4 eye_slope[3];
  V4 right_exp[3];
  V4 up_invh[3];
  V4 fwd_scale[3];
} ProjParams;
static_assert(sizeof(ProjParams)==240);

typedef struct {
  uint32_t width,height,allow_bypass,half_pairs;
} OidnPackParams;
static_assert(sizeof(OidnPackParams)==16);

typedef struct GpuTemporal {
  WGPUDevice device;
  WGPUComputePipeline pack_raw_pipe,project_pipe,oidn_pack_pipe;
  GpuSlot slots[GpuSlots];
  Storage pack_params,proj_params,oidn_params,objs_buf;
  Storage out_raw,packed_buf,packed_read,bypass_buf,bypass_read,status_buf;
  unsigned width,height,stride,mode;
  uint64_t vertices,images,mat_ext,clock;
} GpuTemporal;

static void gt_clear_slots(GpuTemporal *t) {
  for (unsigned i=0;i<GpuSlots;i++) {
    free(t->slots[i].key);
    bs_release(&t->slots[i].raw);
    bs_release(&t->slots[i].guide);
    t->slots[i]=(GpuSlot){0};
  }
}

static void gt_reset_device(GpuTemporal *t) {
  if (t->pack_raw_pipe) wgpuComputePipelineRelease(t->pack_raw_pipe);
  if (t->project_pipe) wgpuComputePipelineRelease(t->project_pipe);
  if (t->oidn_pack_pipe) wgpuComputePipelineRelease(t->oidn_pack_pipe);
  gt_clear_slots(t);
  bs_release(&t->pack_params);
  bs_release(&t->proj_params);
  bs_release(&t->oidn_params);
  bs_release(&t->objs_buf);
  bs_release(&t->out_raw);
  bs_release(&t->packed_buf);
  bs_release(&t->packed_read);
  bs_release(&t->bypass_buf);
  bs_release(&t->bypass_read);
  bs_release(&t->status_buf);
  *t=(GpuTemporal){0};
}

static bool gt_ensure_pipes(Compute *g,GpuTemporal *t) {
  if (t->device!=g->device) {
    gt_reset_device(t);
    t->device=g->device;
  }
  if (!t->pack_raw_pipe) t->pack_raw_pipe=bs_wgsl(g,project_wgsl,"pack_raw");
  if (!t->project_pipe) t->project_pipe=bs_wgsl(g,project_wgsl,"project");
  if (!t->oidn_pack_pipe) t->oidn_pack_pipe=bs_wgsl(g,project_wgsl,"oidn_pack");
  return t->pack_raw_pipe && t->project_pipe && t->oidn_pack_pipe;
}

static bool gt_key_eq(const GpuTemporal *t,const GpuSlot *slot,const float *packet) {
  return slot->key && !memcmp(slot->key,packet,BS_CAM_HISTORY_EXTRA*sizeof(float)) &&
         !memcmp(slot->key+(BS_CAM_HISTORY_EXTRA+1),packet+(BS_CAM_HISTORY_EXTRA+1),
                 sizeof(float)*(t->stride-(BS_CAM_HISTORY_EXTRA+1)));
}

static GpuSlot *gt_lookup(GpuTemporal *t,const float *p,unsigned age,bool *hit) {
  *hit=false;
  unsigned frame=(unsigned)p[BS_CAM_SAMPLE_TICK];
  unsigned idx=frame%GpuSlots;
  (void)age;
  GpuSlot *s=&t->slots[idx];
  if (gt_key_eq(t,s,p)) { *hit=true; s->used=++t->clock; return s; }
  // Check other slots in case of reverse seek.
  for (unsigned j=0;j<GpuSlots;j++) {
    if (j!=idx && gt_key_eq(t,&t->slots[j],p)) {
      *hit=true;
      t->slots[j].used=++t->clock;
      return &t->slots[j];
    }
  }
  s->used=++t->clock;
  return s;
}

static bool gt_fill_prior_objs(const World *curr,const World *past,GpuPriorObj *dst) {
  unsigned n=curr->count;
  for (unsigned id=0;id<n;id++) {
    const Object *co=curr->objects+id,*po=past->objects+id;
    Pose cp=at_time(co,.5f),pp=at_time(po,.5f);
    bool same=!co->moves && !po->moves && memcmp(&co->open.b,&po->open.b,sizeof(Axes))==0;
    Axes od=po->moves ? dual(pp.b) : po->dual;
    V x=od.x*cp.b.x.x+od.y*cp.b.y.x+od.z*cp.b.z.x;
    V y=od.x*cp.b.x.y+od.y*cp.b.y.y+od.z*cp.b.z.y;
    V z=od.x*cp.b.x.z+od.y*cp.b.y.z+od.z*cp.b.z.z;
    dst[id]=(GpuPriorObj){
      .pose_x={pp.b.x.x,pp.b.x.y,pp.b.x.z,0.f},
      .pose_y={pp.b.y.x,pp.b.y.y,pp.b.y.z,0.f},
      .pose_z={pp.b.z.x,pp.b.z.y,pp.b.z.z,0.f},
      .pose_o={pp.o.x,pp.o.y,pp.o.z,same ? 1.f : 0.f},
      .nx={x.x,x.y,x.z,0.f},
      .ny={y.x,y.y,y.z,0.f},
      .nz={z.x,z.y,z.z,0.f},
    };
  }
  return true;
}

static bool gt_ensure_slot(Compute *g,GpuSlot *slot,size_t raw_bytes,size_t guide_bytes,uint32_t stride) {
  if (!slot->key) {
    slot->key=malloc(4ull*stride);
    if (!slot->key) return false;
  }
  WGPUBufferUsage u=WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc;
  return bs_reserve(g,&slot->raw,raw_bytes,u) && bs_reserve(g,&slot->guide,guide_bytes,u);
}

static const char *gt_record_slot(Scene *s,Compute *g,GpuTemporal *t,Exposure e,GpuSlot *slot,
                                  size_t raw_bytes,size_t guide_bytes,double *guide_ms,double *raw_ms,
                                  bool *supported) {
  *supported=true;
  if (!gt_ensure_slot(g,slot,raw_bytes,guide_bytes,s->stride)) { *supported=false; return NULL; }
  const float *p=e.world->c;
  slot->lens=pt_lens(p,.5f);
  e.lens=pt_lens(p,0);
  e.guide_ms=0.0;
  // Pass a dummy Slot carrying only lens so dispatch.c's guide pass has slot->lens.
  Slot dummy={.lens=slot->lens};
  e.slot=&dummy;
  GpuSlotTarget dst={
    .raw=&slot->raw,.guide=&slot->guide,.status=&t->status_buf,
    .pack_params=&t->pack_params,.pack_raw=t->pack_raw_pipe,
  };
  double t0=guide_ms ? gt_now_ms() : 0.0;
  const char *err=pt_gpu_record_slot(s,&e,&dst,supported);
  if (err || !*supported) {
    free(slot->key); slot->key=NULL;
    return err;
  }
  if (guide_ms) {
    double dt=gt_now_ms()-t0;
    *guide_ms+=e.guide_ms;
    *raw_ms+=dt-e.guide_ms;
  }
  memcpy(slot->key,p,4ull*s->stride);
  return NULL;
}

const char *pt_gpu_temporal(Scene *s,Exposure *e,bool *handled) {
  *handled=false;
  if (!e->allow_gpu_temporal || !pt_oidn_enabled() || e->cropped || (e->width&1u)) return NULL;
  const char *f32_env=getenv("BLOODSHOT_DENOISE_F32");
  if (f32_env && !strcmp(f32_env,"1")) return NULL;
  const char *select=getenv("BLOODSHOT_TRACE");
  if (select && !strcmp(select,"cpu")) return NULL;
  const float *p=e->world->c;
  if (p[BS_CAM_OPAQUE_SPP]>0.f || p[BS_CAM_EDGE_BUDGET]>0.f || e->world->stellar) return NULL;
  unsigned count=(unsigned)p[BS_CAM_HISTORY_EXTRA];
  if (s->spheres) count=0;
  if (count>GpuMaxPriors) return NULL;
  size_t n=(size_t)e->width*e->height;
  size_t raw_bytes=n*sizeof(V4);
  size_t guide_bytes=n*96u;
  size_t packed_bytes=n*22u;
  if (guide_bytes>BS_STORAGE_LIMIT || raw_bytes>BS_STORAGE_LIMIT || packed_bytes+16u>BS_STORAGE_LIMIT)
    return NULL;
  Compute *g=bs_compute();
  if (!g->device || g->software) return NULL;
  if (!s->device) {
    s->device=calloc(1,sizeof(TraceBuffers));
    if (!s->device) return NULL;
  }
  if (!s->device->temporal) {
    s->device->temporal=calloc(1,sizeof(GpuTemporal));
    if (!s->device->temporal) return NULL;
  }
  GpuTemporal *t=s->device->temporal;
  if (!gt_ensure_pipes(g,t)) return NULL;
  unsigned mode=!select || !strcmp(select,"auto") ? 0 : !strcmp(select,"wgpu") ? 2 : 3;
  mode|=4u|(pt_accel_mode()<<3u);
  uint64_t me_ver=pt_mat_ext_version(s->mat_ext)^(pt_spheres_version(s->spheres)*0x9e3779b97f4a7c15ull)^
                  (pt_mediums_version(s->mediums)*0xbf58476d1ce4e5b9ull);
  if (t->vertices!=s->bank.version || t->images!=s->maps->version || t->mat_ext!=me_ver ||
      t->stride!=s->stride || t->width!=e->width || t->height!=e->height || t->mode!=mode) {
    gt_clear_slots(t);
    t->vertices=s->bank.version; t->images=s->maps->version; t->mat_ext=me_ver;
    t->stride=s->stride; t->width=e->width; t->height=e->height; t->mode=mode;
    t->clock=1;
  }
  WGPUBufferUsage rw=WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst;
  if (!bs_reserve(g,&t->pack_params,32,WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&t->proj_params,sizeof(ProjParams),WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&t->oidn_params,sizeof(OidnPackParams),WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&t->out_raw,raw_bytes,rw) ||
      !bs_reserve(g,&t->packed_buf,packed_bytes+16u,rw) ||
      !bs_reserve(g,&t->packed_read,packed_bytes+16u,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&t->bypass_buf,raw_bytes,rw) ||
      !bs_reserve(g,&t->bypass_read,raw_bytes,WGPUBufferUsage_MapRead|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&t->status_buf,16u,rw))
    return NULL;

  const bool log_info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
  double guide_ms=0.0,raw_ms=0.0,proj_ms=0.0;
  uint32_t zero_status[4]={0,0,0,0};
  wgpuQueueWriteBuffer(g->queue,t->status_buf.handle,0,zero_status,sizeof zero_status);

  unsigned hits=0,reads=0;
  bool hit=false,supported=true;
  GpuSlot *cur=gt_lookup(t,p,0,&hit);
  const char *err=NULL;
  if (hit) hits++;
  else {
    err=gt_record_slot(s,g,t,*e,cur,raw_bytes,guide_bytes,
                       log_info ? &guide_ms : NULL,log_info ? &raw_ms : NULL,&supported);
    if (err || !supported) return err;
  }
  reads++;

  GpuSlot *priors[GpuMaxPriors]={0};
  unsigned np=0;
  unsigned obj_count=e->world->count;
  size_t obj_stride=obj_count ? (size_t)obj_count : 1u;
  GpuPriorObj *objs=malloc(GpuMaxPriors*obj_stride*sizeof(GpuPriorObj));
  if (!objs) return NULL;
  ProjParams pj={
    .width=e->width,.height=e->height,.obj_count=obj_count,
    .single_bounce=p[BS_CAM_BOUNCES]==1.f ? 1u : 0u,
    .gamma=p[BS_CAM_TEMPORAL_GAMMA],
  };
  for (unsigned age=1;age<=count;age++) {
    const float *past=p+age*t->stride;
    if (!bs_history_compatible(p,past,obj_count,!!e->world->fire)) break;
    World w;
    err=pt_world(&w,s,past);
    if (err) { pt_release(&w); free(objs); return err; }
    Exposure old=*e; old.world=&w; old.media=NULL; old.matte=NULL; old.groups=NULL;
    GpuSlot *ps=gt_lookup(t,past,age,&hit);
    if (hit) hits++;
    else err=gt_record_slot(s,g,t,old,ps,raw_bytes,guide_bytes,
                            log_info ? &guide_ms : NULL,log_info ? &raw_ms : NULL,&supported);
    if (!err && supported) {
      gt_fill_prior_objs(e->world,&w,objs+np*obj_stride);
      Lens l=ps->lens;
      pj.eye_slope[np]=(V4){l.eye.x,l.eye.y,l.eye.z,l.slope};
      pj.right_exp[np]=(V4){l.right.x,l.right.y,l.right.z,w.c[BS_CAM_EXPOSURE]};
      pj.up_invh[np]=(V4){l.up.x,l.up.y,l.up.z,l.slope*2.f/(float)e->height};
      pj.fwd_scale[np]=(V4){l.fwd.x,l.fwd.y,l.fwd.z,(float)e->height/(2.f*l.slope)};
      priors[np++]=ps;
    }
    pt_release(&w);
    if (err || !supported) { free(objs); return err; }
    reads++;
  }
  pj.prior_count=np;

  double tp0=log_info ? gt_now_ms() : 0.0;
  size_t objs_bytes=(np ? np : 1u)*obj_stride*sizeof(GpuPriorObj);
  if (!np) memset(objs,0,objs_bytes);
  if (!bs_upload(g,&t->objs_buf,objs,objs_bytes)) { free(objs); return NULL; }
  free(objs);

  float min_spp=p[BS_CAM_OPAQUE_SPP]>0.f ? lo(p[BS_CAM_SPP],p[BS_CAM_OPAQUE_SPP]) : p[BS_CAM_SPP];
  if (p[BS_CAM_ADAPTIVE_ERROR]>0.f) min_spp=lo(min_spp,p[BS_CAM_MIN_SPP]);
  bool allow_bypass=min_spp>=2.f;

  wgpuQueueWriteBuffer(g->queue,t->proj_params.handle,0,&pj,sizeof pj);
  OidnPackParams op={.width=e->width,.height=e->height,.allow_bypass=allow_bypass ? 1u : 0u,.half_pairs=(uint32_t)(n/2u)};
  wgpuQueueWriteBuffer(g->queue,t->oidn_params.handle,0,&op,sizeof op);

  GpuSlot *p0=np>0 ? priors[0] : cur;
  GpuSlot *p1=np>1 ? priors[1] : cur;
  GpuSlot *p2=np>2 ? priors[2] : cur;
  Binding proj_args[9]={
    {t->proj_params,0},{t->objs_buf,0},{cur->raw,0},{cur->guide,0},
    {p0->raw,0},{p0->guide,0},{p1->raw,0},{p1->guide,0},{p2->raw,0},
  };
  Extras proj_ex={0};
  WGPUBindGroupEntry e9=WGPU_BIND_GROUP_ENTRY_INIT;
  e9.binding=9; e9.buffer=p2->guide.handle; e9.size=p2->guide.size;
  WGPUBindGroupEntry e10=WGPU_BIND_GROUP_ENTRY_INIT;
  e10.binding=10; e10.buffer=t->out_raw.handle; e10.size=t->out_raw.size;
  proj_ex.entries[0]=e9; proj_ex.entries[1]=e10; proj_ex.count=2;

  Binding pack_args[6]={
    {t->oidn_params,0},{t->out_raw,0},{cur->guide,0},
    {t->packed_buf,0},{t->bypass_buf,0},{t->status_buf,0},
  };

  bs_push(g);
  WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
  bool ok=enc!=NULL;
  if (ok) ok=bs_dispatch_inputs(g,enc,t->project_pipe,proj_args,0x1ff,&proj_ex,(e->width+7)/8,(e->height+7)/8,1);
  if (ok) ok=bs_dispatch(g,enc,t->oidn_pack_pipe,pack_args,6,(e->width/2u+7u)/8u,(e->height+7u)/8u,1);
  const uint8_t *mapped=NULL;
  if (ok) {
    wgpuCommandEncoderCopyBufferToBuffer(enc,t->status_buf.handle,0,t->packed_buf.handle,packed_bytes,16u);
    mapped=bs_read_mapped(g,enc,t->packed_buf,t->packed_read,packed_bytes+16u);
  }
  if (enc) wgpuCommandEncoderRelease(enc);
  if (!bs_pop(g) || !ok || !mapped) {
    if (mapped) wgpuBufferUnmap(t->packed_read.handle);
    return PT_WGPU_DISPATCH_FAILED;
  }
  uint32_t st[4];
  memcpy(st,mapped+packed_bytes,sizeof st);
  if (st[0]) {
    wgpuBufferUnmap(t->packed_read.handle);
    gt_clear_slots(t);
    return (st[0]&2u) ? "non-finite Scene3D history" : PT_WGPU_DISPATCH_FAILED;
  }
  const V4 *bypass_ptr=NULL;
  if (allow_bypass && st[1]>0u) {
    bs_push(g);
    WGPUCommandEncoder benc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    if (benc) bypass_ptr=bs_read_mapped(g,benc,t->bypass_buf,t->bypass_read,raw_bytes);
    if (benc) wgpuCommandEncoderRelease(benc);
    if (!bs_pop(g) || !bypass_ptr) {
      if (bypass_ptr) wgpuBufferUnmap(t->bypass_read.handle);
      wgpuBufferUnmap(t->packed_read.handle);
      return PT_WGPU_DISPATCH_FAILED;
    }
  }
  if (log_info) proj_ms=gt_now_ms()-tp0;
  size_t plane_bytes=n*6u;
  const void *col_f16=mapped;
  const void *alb_f16=mapped+plane_bytes;
  const void *nrm_f16=mapped+2u*plane_bytes;
  const float *alpha_f32=(const float *)(mapped+3u*plane_bytes);
  err=pt_oidn_denoise_packed(e,col_f16,alb_f16,nrm_f16,alpha_f32,bypass_ptr,allow_bypass && bypass_ptr!=NULL);
  if (bypass_ptr) wgpuBufferUnmap(t->bypass_read.handle);
  wgpuBufferUnmap(t->packed_read.handle);
  if (err) return err;
  e->oidn_done=true;
  *handled=true;
  if (log_info) {
    unsigned frame=(unsigned)p[BS_CAM_SAMPLE_TICK];
    fprintf(stderr,"trace: temporal-gpu f%u %u prior, %u/%u hits, %u slots "
            "(guide=%.1f, raw=%.1f, project+pack=%.1f ms)\n",
            frame,count,hits,reads,(unsigned)GpuSlots,guide_ms,raw_ms,proj_ms);
  }
  return NULL;
}

void pt_temporal_release(GpuTemporal *t) {
  if (!t) return;
  gt_reset_device(t);
  free(t);
}

#endif
#pragma GCC visibility pop
