// Cache raw measurements only, never a recursive blend. The memory ceiling
// changes the number of re-traces, NOT the set or order of contributors.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "history.h"
#include "oidn.h"
#include "gpu/accel.h"
#include "gpu/temporal.h"
#include "../../mac/temporal_packet.h"

static_assert((int)CameraWords==BsHistoryCameraWords && (int)DrawWords==BsHistoryDrawWords);
#include "maps.h"
#include <stdatomic.h>
#include <stdio.h>
#ifndef _WIN32
#include <time.h>
static double hist_now_ms(void) {
  struct timespec ts;
  return clock_gettime(CLOCK_MONOTONIC,&ts)==0 ? (double)ts.tv_sec*1e3+(double)ts.tv_nsec*1e-6 : 0.0;
}
#else
static double hist_now_ms(void) { return 0.0; }
#endif

enum { Slots=PriorLimit+1, Capacity=16*Slots, CacheBytes=512<<20 };
typedef struct History {
  Slot slots[Capacity];
  uint64_t used[Capacity],clock;
  unsigned width,height,stride,limit,span,mode;
  uint64_t vertices,images,mat_ext;
  uint32_t *budget;
  float *mass;
  size_t scratch_cap;
} History;
static void discard(Slot *s) {
  free(s->key);
  free(s->raw);
  free(s->guide);
  free(s->echo);
  *s=(Slot){0};
}
static bool equal(const History *h,const Slot *slot,const float *packet) {
  return slot->key && !memcmp(slot->key,packet,BS_CAM_HISTORY_EXTRA*sizeof(float)) &&
         !memcmp(slot->key+(BS_CAM_HISTORY_EXTRA+1),packet+(BS_CAM_HISTORY_EXTRA+1),
                 sizeof(float)*(h->stride-(BS_CAM_HISTORY_EXTRA+1)));
}
// One set per frame in the reconstruction window. Keep other phases of
// this tick resident when space permits. A hash of a transform or a tap
// number is not an identity: only the complete raw packet is a hit.
// Each age has its own set, so reading the past can't evict the current
// plate while pt_project_row is still using it.
static Slot *lookup(History *h,const float *p,unsigned age,Slot *fallback,bool *hit) {
  *hit=false;
  if (age>=h->span) return fallback;
  unsigned frame=(unsigned)p[BS_CAM_SAMPLE_TICK],start=frame%h->span;
  unsigned choice=start;
  uint64_t oldest=UINT64_MAX;
  for (unsigned j=start;j<h->limit;j+=h->span) {
    Slot *s=&h->slots[j];
    if (equal(h,s,p)) {
      choice=j;
      *hit=true;
      break;
    }
    // Retire the old tick before allocating another slot for this one.
    // Keep looking in case a reverse seek has already cached this packet.
    uint64_t rank=!s->key ? 1 : s->key[BS_CAM_SAMPLE_TICK]!=p[BS_CAM_SAMPLE_TICK] ? 0 : h->used[j];
    if (rank<oldest) { oldest=rank; choice=j; }
  }
  h->used[choice]=++h->clock;
  return &h->slots[choice];
}
typedef struct {
  const V4 *raw;
  unsigned width;
  atomic_bool bad;
} FiniteJob;
static void check_finite_row(void *ctx,unsigned y) {
  FiniteJob *j=ctx;
  if (atomic_load_explicit(&j->bad,memory_order_relaxed)) return;
  const V4 *row=j->raw+(size_t)y*j->width;
  for (unsigned x=0;x<j->width;x++) {
    V4 v=row[x];
    if (!finite3(v.xyz) || !isfinite(v.w)) {
      atomic_store_explicit(&j->bad,true,memory_order_relaxed);
      return;
    }
  }
}
static bool build_prior_view(const World *curr,const World *past,Slot *slot,unsigned height,PriorView *pv) {
  unsigned n=curr->count;
  PriorObject *objs=n ? malloc((size_t)n*sizeof(PriorObject)) : NULL;
  if (n && !objs) return false;
  for (unsigned id=0;id<n;id++) {
    const Object *co=curr->objects+id,*po=past->objects+id;
    Pose cp=at_time(co,.5f),pp=at_time(po,.5f);
    bool same=!co->moves && !po->moves && memcmp(&co->open.b,&po->open.b,sizeof(Axes))==0;
    Axes od=po->moves ? dual(pp.b) : po->dual;
    Axes xf={
      od.x*cp.b.x.x+od.y*cp.b.y.x+od.z*cp.b.z.x,
      od.x*cp.b.x.y+od.y*cp.b.y.y+od.z*cp.b.z.y,
      od.x*cp.b.x.z+od.y*cp.b.y.z+od.z*cp.b.z.z,
    };
    objs[id]=(PriorObject){.pose=pp,.normal_xform=xf,.same_basis=same};
  }
  *pv=(PriorView){
    .slot=slot,.objects=objs,.exposure=past->c[BS_CAM_EXPOSURE],
    .inv_h_slope=slot->lens.slope*2.f/(float)height,
    .proj_scale=(float)height/(2.f*slot->lens.slope),.count=n,
  };
  return true;
}
static const char *record(Scene *s,History *h,Exposure e,V4 *tmp,Slot *slot,bool *has_matte,bool *has_groups,
                          double *guide_ms,double *raw_ms,double *filter_ms) {
  size_t n=(size_t)e.width*e.height;
  if (!slot->key) {
    slot->key=malloc(4ull*s->stride);
    slot->raw=malloc(n*sizeof(V4));
    slot->guide=malloc(n*sizeof(Guide));
    slot->echo=malloc(n*sizeof(Echo));
    if (!slot->key || !slot->raw || !slot->guide || !slot->echo) {
      discard(slot); return "cannot allocate Scene3D temporal slot";
    }
  }
  const bool log_info=guide_ms!=NULL;
  double t0=log_info ? hist_now_ms() : 0.0;
  const float *p=e.world->c;
  slot->lens=pt_lens(p,.5f);
  e.lens=pt_lens(p,0);
  e.output=slot->raw; e.guide=slot->guide;
  e.slot=slot;
  if (!h->budget || h->scratch_cap<n) {
    uint32_t *nb=malloc(n*sizeof(uint32_t));
    if (!nb) { discard(slot); return "cannot allocate temporal budgets"; }
    free(h->budget); h->budget=nb;
    if (h->scratch_cap<n) {
      free(h->mass);
      h->mass=NULL;
      h->scratch_cap=n;
    }
  }
  e.budget=h->budget;
  double t1=log_info ? hist_now_ms() : 0.0;
  const char *err=pt_raw(s,&e);
  if (err) { discard(slot); return err; }
  double t2=log_info ? hist_now_ms() : 0.0;
  if (has_matte) *has_matte=e.has_matte;
  if (has_groups) *has_groups=e.has_groups;
  if (pt_oidn_enabled()) {
    // Combine split lobes without running CPU à-trous; OIDN denoises once after temporal merge.
    if (e.has_glossy && e.glossy)
      for (size_t j=0;j<n;j++) e.output[j]+=e.glossy[j];
  } else {
    // A tight spatial prefilter of this exposure only. Filtering the blend
    // instead can leak stale illumination into a newly uncovered pixel.
    pt_filter(&e,tmp);
  }
  double t3=log_info ? hist_now_ms() : 0.0;
  if (log_info) { *guide_ms+=t1-t0+e.guide_ms; *raw_ms+=t2-t1-e.guide_ms; *filter_ms+=t3-t2; }
  FiniteJob fj={.raw=slot->raw,.width=e.width,.bad=false};
  bs_rows(e.height,check_finite_row,&fj);
  if (atomic_load_explicit(&fj.bad,memory_order_relaxed)) { discard(slot); return "non-finite Scene3D history"; }
  memcpy(slot->key,p,4ull*s->stride);
  return NULL;
}
const char *pt_temporal(Scene *s,Exposure *e,V4 *tmp) {
  bool gpu_handled=false;
  const char *gpu_err=pt_gpu_temporal(s,e,&gpu_handled);
  if (gpu_err || gpu_handled) return gpu_err;
  if (!s->history) s->history=calloc(1,sizeof(History));
  History *h=s->history;
  if (!h) return "cannot allocate Scene3D timeline";
  const float *p=e->world->c;
  unsigned frame=p[BS_CAM_SAMPLE_TICK],count=p[BS_CAM_HISTORY_EXTRA];
  size_t n=(size_t)e->width*e->height;
  size_t bytes=4ull*s->stride+n*(sizeof(V4)+sizeof(Guide)+sizeof(Echo));
  const char *select=getenv("BLOODSHOT_TRACE");
  unsigned mode=!select || !strcmp(select,"auto") ? 0 : !strcmp(select,"cpu") ? 1 :
                !strcmp(select,"wgpu") ? 2 : 3;
  if (pt_oidn_enabled()) mode|=4u;
  mode|=(pt_accel_mode()<<3u);
  uint64_t me_ver=pt_mat_ext_version(s->mat_ext)^(pt_spheres_version(s->spheres)*0x9e3779b97f4a7c15ull)^(pt_mediums_version(s->mediums)*0xbf58476d1ce4e5b9ull);
  if (s->spheres) count=0;
  if (h->vertices!=s->bank.version || h->images!=s->maps->version || h->mat_ext!=me_ver || h->stride!=s->stride ||
      h->width!=e->width || h->height!=e->height || h->mode!=mode) {
    for (unsigned i=0;i<h->limit;i++)
      discard(&h->slots[i]);
    if (h->width!=e->width || h->height!=e->height) {
      free(h->budget);
      free(h->mass);
      h->budget=NULL;
      h->mass=NULL;
      h->scratch_cap=0;
    }
    h->mode=mode;
    h->stride=s->stride;
    h->width=e->width;
    h->height=e->height;
    h->vertices=s->bank.version; h->images=s->maps->version; h->mat_ext=me_ver;
    h->limit=lo(Capacity,CacheBytes/bytes);
    h->span=lo(Slots,h->limit);
    h->clock=1;
  }
  const bool log_info=getenv("BLOODSHOT_GPU_INFO")!=NULL;
  double guide_ms=0.0,raw_ms=0.0,filter_ms=0.0,proj_ms=0.0;
  Slot now={0},prior={0};
  PriorView cached[PriorLimit]={0};
  unsigned n_cached=0;
  bool hit;
  Slot *source=lookup(h,p,0,&now,&hit);
  const bool oidn=pt_oidn_enabled();
  const char *err=NULL;
  unsigned hits=0,reads=0;
  if (hit && !e->media && !e->matte && !e->groups) hits++;
  else if ((err=record(s,h,*e,tmp,source,&e->has_matte,&e->has_groups,
                       log_info ? &guide_ms : NULL,log_info ? &raw_ms : NULL,log_info ? &filter_ms : NULL))) goto done;
  reads++;
  unsigned age=1;
  for (;age<=count && age<h->span;age++) {
    const float *past=p+age*h->stride;
    if (!bs_history_compatible(p,past,e->world->count,!!e->world->fire)) { age=count+1; break; }
    World w;
    err=pt_world(&w,s,past);
    if (err) { pt_release(&w); goto done; }
    Exposure old=*e; old.world=&w; old.media=NULL; old.matte=NULL; old.groups=NULL;
    Slot *ps=lookup(h,past,age,&prior,&hit);
    if (hit) hits++;
    else err=record(s,h,old,tmp,ps,NULL,NULL,
                    log_info ? &guide_ms : NULL,log_info ? &raw_ms : NULL,log_info ? &filter_ms : NULL);
    if (!err && !build_prior_view(e->world,&w,ps,e->height,&cached[n_cached]))
      err="cannot allocate temporal prior poses";
    pt_release(&w);
    if (err) goto done;
    n_cached++;
    reads++;
  }
  bool has_tail=age<=count && bs_history_compatible(p,p+age*h->stride,e->world->count,!!e->world->fire);
  if (has_tail && (!h->mass || h->scratch_cap<n)) {
    float *nm=malloc(n*sizeof(float));
    if (!nm) { err="cannot allocate Scene3D sample weights"; goto done; }
    free(h->mass); h->mass=nm;
    if (h->scratch_cap<n) {
      free(h->budget);
      h->budget=NULL;
      h->scratch_cap=n;
    }
  }
  {
    double tp0=log_info ? hist_now_ms() : 0.0;
    Merge m={
      .e=e,.current=source,.priors=cached,.prior_count=n_cached,
      .mass=has_tail ? h->mass : NULL,.oidn=oidn,
      .finalize=!has_tail,.copy_guide=true,.init_output=true,
    };
    bs_rows(e->height,pt_merge_row,&m);
    if (log_info && n_cached) proj_ms+=hist_now_ms()-tp0;
  }
  if (has_tail) {
    for (;age<=count;age++) {
      const float *past=p+age*h->stride;
      if (!bs_history_compatible(p,past,e->world->count,!!e->world->fire)) break;
      World w;
      err=pt_world(&w,s,past);
      if (err) { pt_release(&w); goto done; }
      Exposure old=*e; old.world=&w; old.media=NULL; old.matte=NULL; old.groups=NULL;
      Slot *ps=lookup(h,past,age,&prior,&hit);
      if (hit) hits++;
      else err=record(s,h,old,tmp,ps,NULL,NULL,
                      log_info ? &guide_ms : NULL,log_info ? &raw_ms : NULL,log_info ? &filter_ms : NULL);
      PriorView tail={0};
      if (!err && !build_prior_view(e->world,&w,ps,e->height,&tail))
        err="cannot allocate temporal prior poses";
      pt_release(&w);
      if (err) { free(tail.objects); goto done; }
      double tp0=log_info ? hist_now_ms() : 0.0;
      Merge m={
        .e=e,.current=source,.priors=&tail,.prior_count=1,.mass=h->mass,.oidn=oidn,
        .finalize=false,.copy_guide=false,.init_output=false,
      };
      bs_rows(e->height,pt_merge_row,&m);
      if (log_info) proj_ms+=hist_now_ms()-tp0;
      free(tail.objects);
      reads++;
    }
    for (size_t i=0;i<n;i++) if (h->mass[i]>1) {
      e->output[i]/=h->mass[i];
      e->output[i].w/=h->mass[i];
    }
  }
done:
  for (unsigned k=0;k<n_cached;k++) free(cached[k].objects);
  discard(&now); discard(&prior);
  if (!err && log_info)
    fprintf(stderr,"trace: temporal f%u %u prior, %u/%u hits, %zu B/slot, %u resident limit "
            "(guide=%.1f, raw=%.1f, filter=%.1f, project=%.1f ms)\n",
            frame,count,hits,reads,bytes,h->limit,guide_ms,raw_ms,filter_ms,proj_ms);
  return err;
}
