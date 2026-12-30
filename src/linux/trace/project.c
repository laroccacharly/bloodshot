// Reproject in the prior camera, at the prior pose of both endpoints.
// No grid velocity approximation: reflected subjects can travel farther
// than the search window, or be behind the plane of the real camera.
#include "history.h"
#include "air.h"

typedef struct {
  Guide g;
  Echo echo;
  V expected;
  float depth;
} Match;
static inline V in_pose(const PriorView *pv,unsigned id,V local) {
  return point(pv->objects[id].pose,local);
}
static inline V2 screen(Lens l,float proj_scale,V p,float half_w,float half_h) {
  V q=p-l.eye;
  float z=dot(l.fwd,q);
  if (z<=0) return (V2){-2,-2};
  return (V2){half_w,half_h}+(V2){dot(l.right,q),-dot(l.up,q)}*(proj_scale/z);
}
static inline V virtual_hit(const PriorView *pv,Guide g,Echo echo,V n) {
  Pose front=pv->objects[g.id].pose;
  V real=in_pose(pv,echo.target,echo.local);
  if (echo.kind==Transmit) return real+mul(front.b,echo.displacement);
  return real-2*dot(real-point(front,g.local),n)*n;
}
static inline V prior_normal(const PriorView *pv,Guide g) {
  const PriorObject *po=&pv->objects[g.id];
  return po->same_basis ? g.normal : unit(mul(po->normal_xform,g.normal));
}
static V2 location(const Merge *m,const PriorView *pv,Match *match,int x,int y,float half_w,float half_h) {
  int w=m->e->width,h=m->e->height;
  Lens old=pv->slot->lens;
  Guide g=match->g;
  Echo b=match->echo;
  V anchor=in_pose(pv,g.id,g.local);
  match->depth=dot(old.fwd,anchor-old.eye);
  match->expected=prior_normal(pv,g);
  if (b.kind!=Diffuse) {
    if (b.target!=Gap)
      return screen(old,pv->proj_scale,virtual_hit(pv,g,b,match->expected),half_w,half_h);
    // The principal ray passed beside an edge, but the pixel still collects
    // glossy/AA light from it. Extend the nearest virtual motion *vector*,
    // not colour or visibility, a few pixels into the missing footprint.
    for (int r=1;r<=4;r++)
      for (int j=-r;j<=r;j++)
        for (int i=-r;i<=r;i++) {
      int a=x+i,c=y+j;
      if ((abs(j)!=r && abs(i)!=r) || a<0 || a>=w || c<0 || c>=h) continue;
      unsigned q=(unsigned)a+(unsigned)w*(unsigned)c;
      Echo next=m->current->echo[q];
      if (next.kind!=b.kind || next.target==Gap) continue;
      Guide z=m->current->guide[q];
      if (g.id!=z.id || dot(g.normal,z.normal)<.995f) continue;
      V at=virtual_hit(pv,z,next,prior_normal(pv,z));
      return screen(old,pv->proj_scale,at,half_w,half_h)-(V2){(float)i,(float)j};
    }
  }
  return screen(old,pv->proj_scale,anchor,half_w,half_h);
}
static inline bool visible(const PriorView *pv,Match a,unsigned p) {
  const Guide *pg=&pv->slot->guide[p];
  if (pg->id!=a.g.id) return false;
  const Echo *pb=&pv->slot->echo[p];
  if (pb->target!=a.echo.target || pb->kind!=a.echo.kind ||
      fabsf(pg->rough-a.g.rough)>.08f || dot(pg->normal,a.expected)<.975f ||
      fabsf(pb->visibility-a.echo.visibility)>.12f || peak(vabs(a.g.tint-pg->tint))>.18f) return false;
  if (pb->kind==Diffuse) {
    float tilt=hi(.1f,fabsf(dot(pg->normal,pv->slot->lens.fwd)));
    if (fabsf(a.depth-pg->z)>a.depth*(.003f+2*pv->inv_h_slope/tilt)) return false;
  } else if (pb->target!=Gap) {
    Pose o=pv->objects[pb->target].pose;
    V delta=mul(o.b,pb->local-a.echo.local);
    float px=(pg->z+pg->second)*pv->inv_h_slope;
    if (dot(delta,delta)>sq(4*px)) return false;
  }
  return true;
}
static bool gather(const Merge *m,const PriorView *pv,Match a,V2 q,bool single_bounce,V4 *result) {
  int w=m->e->width,h=m->e->height;
  if (!(q.x>-.75f && q.x<w-.25f && q.y>-.75f && q.y<h-.25f)) return false;
  if (m->oidn) {
    // Keep temporal reprojection spatially uncorrelated for OIDN: resampling raw
    // noisy exposures with 4x4 Catmull-Rom creates correlated multi-pixel clumps
    // that OIDN preserves as surface texture.
    int nx=(int)floorf(q.x+.5f),ny=(int)floorf(q.y+.5f);
    if (nx<0) nx=0; else if (nx>=w) nx=w-1;
    if (ny<0) ny=0; else if (ny>=h) ny=h-1;
    unsigned p=(unsigned)ny*(unsigned)w+(unsigned)nx;
    if (!visible(pv,a,p)) return false;
    V4 tap=pv->slot->raw[p];
    V scale=vmax(a.g.tint,rgb(.015f))/vmax(pv->slot->guide[p].tint,rgb(.015f));
    float past=pv->slot->echo[p].flux;
    if (past>1.e-5f && a.echo.flux>0) {
      float ratio=a.echo.flux/past;
      if (ratio>1.5f || ratio<.66667f) return false;
      float direct=single_bounce ? 1 : sat(past*pv->exposure/hi(.01f,lum(tap.xyz)));
      scale=rgb(lerp(1,ratio,direct));
    }
    result->xyz=vmax(tap.xyz*scale,rgb(0));
    result->w=tap.w*sq(lum(scale));
    return true;
  }
  int x=(int)floorf(q.x),y=(int)floorf(q.y);
  float u=q.x-x,v=q.y-y;
  bool cubic=x>0 && y>0 && x+2<w && y+2<h && a.echo.kind==Diffuse;
  for (int j=-1;cubic && j<=2;j++)
    for (int i=-1;i<=2;i++) {
    if (!visible(pv,a,(unsigned)(y+j)*(unsigned)w+(unsigned)(x+i))) { cubic=false; break; }
  }
  V4 kx=cubic ? catmull(u) : (V4){0,1-u,u,0};
  V4 ky=cubic ? catmull(v) : (V4){0,1-v,v,0};
  V4 sum={0};
  float mass=0;
  int left=cubic ? -1 : 0,right=cubic ? 2 : 1;
  for (int j=left;j<=right;j++)
    for (int i=left;i<=right;i++) {
    float weight=kx[i+1]*ky[j+1];
    if (!weight || x+i<0 || y+j<0 || x+i>=w || y+j>=h) continue;
    unsigned p=(unsigned)(y+j)*(unsigned)w+(unsigned)(x+i);
    if (!cubic && !visible(pv,a,p)) continue;
    V4 tap=pv->slot->raw[p];
    V scale=vmax(a.g.tint,rgb(.015f))/vmax(pv->slot->guide[p].tint,rgb(.015f));
    float past=pv->slot->echo[p].flux;
    if (past>1.e-5f && a.echo.flux>0) {
      float ratio=a.echo.flux/past;
      if (ratio>1.5f || ratio<.66667f) return false;
      float direct=single_bounce ? 1 : sat(past*pv->exposure/hi(.01f,lum(tap.xyz)));
      scale=rgb(lerp(1,ratio,direct));
    }
    sum.xyz+=tap.xyz*scale*weight;
    sum.w+=tap.w*sq(weight*lum(scale));
    mass+=weight;
  }
  if (mass<.4f) return false;
  sum/=mass;
  sum.xyz=vmax(sum.xyz,rgb(0));
  sum.w/=mass;
  *result=sum;
  return true;
}
static inline void compute_stats(const Slot *s,int w,int h,int x,int y,uint32_t id,
                                 V *mean_out,V *base_var_out) {
  unsigned p=(unsigned)y*(unsigned)w+(unsigned)x;
  V sum=rgb(0),sum2=rgb(0);
  float n=0;
  int y0=y>0 ? y-1 : 0,y1=y+1<h ? y+1 : h-1;
  int x0=x>0 ? x-1 : 0,x1=x+1<w ? x+1 : w-1;
  for (int b=y0;b<=y1;b++) {
    unsigned row=(unsigned)b*(unsigned)w;
    for (int a=x0;a<=x1;a++) {
      unsigned q=row+(unsigned)a;
      if (s->guide[q].id!=id) continue;
      V v=s->raw[q].xyz;
      sum+=v;
      sum2+=v*v;
      n++;
    }
  }
  V mean=sum/n;
  *mean_out=mean;
  *base_var_out=sum2/n-mean*mean+s->raw[p].w;
}
void pt_merge_row(void *ptr,unsigned y) {
  const Merge *m=ptr;
  Exposure *e=m->e;
  const unsigned w=e->width,h=e->height;
  const size_t row_off=(size_t)y*w;
  const Slot *cur=m->current;
  if (m->copy_guide && e->guide)
    memcpy(e->guide+row_off,cur->guide+row_off,(size_t)w*sizeof(Guide));
  if (!m->prior_count) {
    if (m->init_output)
      memcpy(e->output+row_off,cur->raw+row_off,(size_t)w*sizeof(V4));
    return;
  }
  const float half_w=(w-1)*.5f,half_h=(h-1)*.5f;
  const float gamma=e->world->c[BS_CAM_TEMPORAL_GAMMA];
  const bool single_bounce=e->world->c[BS_CAM_BOUNCES]==1;
  const PriorView *priors=m->priors;
  const unsigned np=m->prior_count;
  const bool init_out=m->init_output,fin=m->finalize;
  for (unsigned x=0;x<w;x++) {
    unsigned p=(unsigned)(row_off+x);
    V4 acc=init_out ? cur->raw[p] : e->output[p];
    float mass=init_out ? 1.f : m->mass[p];
    Guide g=cur->guide[p];
    if (g.id<Mixed) {
      Match a={.g=g,.echo=cur->echo[p]};
      bool have_stats=false;
      V mean=rgb(0),base_var=rgb(0);
      for (unsigned k=0;k<np;k++) {
        const PriorView *pv=&priors[k];
        V2 pos=location(m,pv,&a,(int)x,(int)y,half_w,half_h);
        V4 tap;
        if (!gather(m,pv,a,pos,single_bounce,&tap)) continue;
        if (!have_stats) {
          compute_stats(cur,(int)w,(int)h,(int)x,(int)y,g.id,&mean,&base_var);
          have_stats=true;
        }
        V dev=sqrt3(vmax(rgb(0),base_var+tap.w));
        V radius=gamma*(dev+.01f+.05f*mean);
        tap.xyz=vmin(mean+radius,vmax(mean-radius,tap.xyz));
        mass+=1.f;
        acc+=tap;
      }
    }
    if (fin) {
      if (mass>1.f) {
        acc/=mass;
        acc.w/=mass;
      }
      e->output[p]=acc;
    } else {
      e->output[p]=acc;
      m->mass[p]=mass;
    }
  }
}
