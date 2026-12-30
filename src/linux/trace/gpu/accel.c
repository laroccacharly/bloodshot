// Hardware ray-query acceleration structure builder and cache (BLAS per mesh,
// static TLAS + optional sliced mover TLAS per exposure).
#include "accel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

enum { PT_RQ_OFF = 0, PT_RQ_SLICED = 1, PT_RQ_EXACT = 2 };

unsigned pt_accel_mode(void) {
#ifdef WGPU_NATIVE_HAS_RAY_QUERY
  const char *v = getenv("BLOODSHOT_RAY_QUERY");
  if (!v || !v[0] || strcmp(v, "auto") == 0 || strcmp(v, "sliced") == 0) return PT_RQ_SLICED;
  if (strcmp(v, "exact") == 0) return PT_RQ_EXACT;
  if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) return PT_RQ_OFF;
  return PT_RQ_SLICED;
#else
  return PT_RQ_OFF;
#endif
}

#ifndef WGPU_NATIVE_HAS_RAY_QUERY

bool pt_accel_eligible(const Compute *g, const World *w, const Layout *layout) {
  (void)g; (void)w; (void)layout;
  return false;
}

const char *pt_accel_prepare(Compute *g, TraceBuffers *b, const World *w, Extras *extra,
                             unsigned *static_out, unsigned *mover_out, unsigned *slices_out) {
  (void)g; (void)b; (void)w; (void)extra;
  if (static_out) *static_out = 0;
  if (mover_out) *mover_out = 0;
  if (slices_out) *slices_out = 0;
  return "ray_query not compiled into this wgpu-native build";
}
void pt_accel_release(struct PtAccel *a) { (void)a; }

#else

typedef struct {
  WGPUBlas blas;
  uint32_t first_index;
  uint32_t index_count;
  uint32_t ix_off;
  uint32_t tri_count;
} BlasSlot;

typedef struct PtAccel {
  WGPUDevice device;
  uint64_t bank_version;
  uint32_t mesh_count;
  BlasSlot *meshes;
  Storage blas_indices;
  uint32_t *mesh_ix;
  size_t mesh_ix_len;
  WGPUTlas static_tlas;
  uint32_t static_cap;
  WGPUTlas mover_tlas;
  uint32_t mover_cap;
  Storage rq_map;
  WGPUBindGroupEntryTlas tlas_ext[2];
} PtAccel;

static unsigned rq_slices_env(void) {
  const char *v = getenv("BLOODSHOT_RQ_SLICES");
  if (!v || !v[0]) return 15u;
  int n = atoi(v);
  if (n < 1) n = 1;
  if (n > 63) n = 63;
  // Prefer odd slice counts so the middle slice lands on exact t = 0.5.
  if ((n & 1) == 0 && n < 63) n += 1;
  return (unsigned)n;
}

bool pt_accel_eligible(const Compute *g, const World *w, const Layout *layout) {
  if (!g || !g->ray_query || g->software || !w || !layout || layout->paged) return false;
  if (pt_accel_mode() == PT_RQ_OFF) return false;
  if (!w->count || !w->bank || w->bank->deform || w->bank->grooms || w->alpha || w->med_tlas_nulls) return false;
  for (unsigned j = 0; j < w->count; ++j) {
    const Object *o = w->objects + j;
    if (!o->mask) continue;
    if (o->canopy) return false;
    if (w->bank->meshes[o->mesh].span.count & MotionBit) return false;
  }
  return true;
}

static void accel_clear_blases(PtAccel *a) {
  for (uint32_t j = 0; j < a->mesh_count; ++j) {
    if (a->meshes[j].blas) wgpuBlasRelease(a->meshes[j].blas);
  }
  free(a->meshes);
  a->meshes = NULL;
  a->mesh_count = 0;
  free(a->mesh_ix);
  a->mesh_ix = NULL;
  a->mesh_ix_len = 0;
  a->bank_version = 0;
}

static void accel_clear_all(PtAccel *a) {
  accel_clear_blases(a);
  bs_release(&a->blas_indices);
  bs_release(&a->rq_map);
  if (a->static_tlas) { wgpuTlasRelease(a->static_tlas); a->static_tlas = NULL; }
  if (a->mover_tlas) { wgpuTlasRelease(a->mover_tlas); a->mover_tlas = NULL; }
  a->static_cap = 0;
  a->mover_cap = 0;
  a->device = NULL;
}

typedef struct {
  uint32_t *vi;
  uint32_t *ix;
  uint32_t tri_n;
  uint32_t word_cur;
} MeshEmit;

static void walk_mesh_tree(const Tree *tree, unsigned i, const Bank *bank, const Span *span, MeshEmit *out) {
  Node n = tree->nodes[i];
  if (n.count) {
    out->word_cur += 1u; // count word
    for (uint32_t k = n.start; k < n.start + n.count; ++k) {
      unsigned id = tree->order[k];
      const uint32_t *tri = bank->indices + span->index + 3u * id;
      out->vi[3u * out->tri_n + 0u] = span->start + tri[0];
      out->vi[3u * out->tri_n + 1u] = span->start + tri[1];
      out->vi[3u * out->tri_n + 2u] = span->start + tri[2];
      out->ix[out->tri_n] = out->word_cur;
      out->tri_n += 1u;
      out->word_cur += 4u;
    }
  } else {
    walk_mesh_tree(tree, n.start, bank, span, out);
    walk_mesh_tree(tree, n.start + 1u, bank, span, out);
  }
}

static bool rebuild_blases(Compute *g, TraceBuffers *b, PtAccel *a, const Bank *bank,
                           WGPUBlasBuildEntry **entries_out, WGPUBlasTriangleGeometryDesc **geoms_out,
                           size_t *count_out) {
  accel_clear_blases(a);
  uint32_t meshes = bank->ns / 4u;
  a->meshes = calloc(meshes, sizeof(BlasSlot));
  if (!a->meshes) return false;
  a->mesh_count = meshes;

  size_t total_tris = 0;
  for (uint32_t j = 0; j < meshes; ++j)
    if (bank->meshes[j].tree.used) total_tris += bank->meshes[j].span.length / 3u;
  if (!total_tris) {
    a->bank_version = bank->version;
    return true;
  }

  uint32_t *vi = malloc(total_tris * 3u * sizeof(uint32_t));
  uint32_t *ix = malloc(total_tris * sizeof(uint32_t));
  if (!vi || !ix) { free(vi); free(ix); return false; }

  size_t tri_off = 0;
  uint32_t built_count = 0;
  for (uint32_t j = 0; j < meshes; ++j) {
    const Mesh *m = bank->meshes + j;
    if (!m->tree.used || !m->span.length) continue;
    MeshEmit em = {
      .vi = vi + 3u * tri_off,
      .ix = ix + tri_off,
      .tri_n = 0,
      .word_cur = b->mesh_words[j],
    };
    walk_mesh_tree(&m->tree, 0, bank, &m->span, &em);
    a->meshes[j].first_index = (uint32_t)(3u * tri_off);
    a->meshes[j].index_count = 3u * em.tri_n;
    a->meshes[j].ix_off = (uint32_t)tri_off;
    a->meshes[j].tri_count = em.tri_n;
    tri_off += em.tri_n;
    if (em.tri_n) built_count += 1u;
  }

  size_t vi_bytes = tri_off * 3u * sizeof(uint32_t);
  bool ok = bs_reserve(g, &a->blas_indices, vi_bytes,
                       WGPUBufferUsage_BlasInput | WGPUBufferUsage_CopyDst);
  if (ok) wgpuQueueWriteBuffer(g->queue, a->blas_indices.handle, 0, vi, vi_bytes);
  free(vi);
  if (!ok) { free(ix); return false; }

  a->mesh_ix = ix;
  a->mesh_ix_len = tri_off;

  WGPUBlasBuildEntry *entries = calloc(built_count, sizeof(WGPUBlasBuildEntry));
  WGPUBlasTriangleGeometryDesc *geoms = calloc(built_count, sizeof(WGPUBlasTriangleGeometryDesc));
  if (!entries || !geoms) { free(entries); free(geoms); return false; }

  uint32_t vcount = bank->packed_nv / 8u;
  size_t k = 0;
  for (uint32_t j = 0; j < meshes; ++j) {
    if (!a->meshes[j].tri_count) continue;
    geoms[k] = (WGPUBlasTriangleGeometryDesc){
      .vertexCount = vcount,
      .indexCount = a->meshes[j].index_count,
      .firstVertex = 0,
      .firstIndex = a->meshes[j].first_index,
      .vertexStride = 32,
      .vertexBuffer = b->vertices.buffer.handle,
      .indexBuffer = a->blas_indices.handle,
    };
    a->meshes[j].blas = wgpuDeviceCreateBlas(g->device, &geoms[k], 1, 0);
    if (!a->meshes[j].blas) { free(entries); free(geoms); return false; }
    entries[k] = (WGPUBlasBuildEntry){
      .blas = a->meshes[j].blas,
      .geometries = &geoms[k],
      .geometryCount = 1,
    };
    ++k;
  }
  a->bank_version = bank->version;
  *entries_out = entries;
  *geoms_out = geoms;
  *count_out = k;
  return true;
}

static void pose_to_xform(Pose p, float xoff, float out[12]) {
  out[0] = p.b.x.x; out[1] = p.b.y.x; out[2] = p.b.z.x; out[3] = p.o.x + xoff;
  out[4] = p.b.x.y; out[5] = p.b.y.y; out[6] = p.b.z.y; out[7] = p.o.y;
  out[8] = p.b.x.z; out[9] = p.b.y.z; out[10] = p.b.z.z; out[11] = p.o.z;
}

static Box swept_object_box(const Object *o, const Mesh *m) {
  Box local = node_box(m->tree.nodes[0]);
  Box out = empty_box();
  for (int s = 0; s <= 4; ++s) {
    Pose p = at_time(o, (float)s * 0.25f);
    for (int c = 0; c < 8; ++c) {
      V pt = v3((c & 1) ? local.max.x : local.min.x,
                (c & 2) ? local.max.y : local.min.y,
                (c & 4) ? local.max.z : local.min.z);
      out = include(out, mul(p.b, pt) + p.o);
    }
  }
  out.min -= rgb(1e-4f);
  out.max += rgb(1e-4f);
  return out;
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
}

const char *pt_accel_prepare(Compute *g, TraceBuffers *b, const World *w, Extras *extra,
                             unsigned *static_out, unsigned *mover_out, unsigned *slices_out) {
  if (!b->accel) b->accel = calloc(1, sizeof(PtAccel));
  PtAccel *a = b->accel;
  if (!a) return "cannot allocate ray-query state";
  if (a->device != g->device) {
    accel_clear_all(a);
    a->device = g->device;
  }

  bs_push(g);
  WGPUBlasBuildEntry *blas_entries = NULL;
  WGPUBlasTriangleGeometryDesc *blas_geoms = NULL;
  size_t blas_build_n = 0;
  if (a->bank_version != w->bank->version) {
    if (!rebuild_blases(g, b, a, w->bank, &blas_entries, &blas_geoms, &blas_build_n)) {
      bs_pop(g);
      return "cannot build ray-query BLASes";
    }
  }

  unsigned mode = pt_accel_mode();
  unsigned n_static = 0, n_movers = 0;
  for (unsigned j = 0; j < w->count; ++j) {
    const Object *o = w->objects + j;
    if (!o->mask || !a->meshes[o->mesh].blas) continue;
    if (o->moves) ++n_movers;
    else ++n_static;
  }
  unsigned slices = (n_movers && mode == PT_RQ_SLICED) ? rq_slices_env() : 0u;
  unsigned exact_movers = (n_movers && mode == PT_RQ_EXACT) ? n_movers : 0u;

  WGPUTlasInstanceDesc *s_insts = n_static ? malloc(n_static * sizeof *s_insts) : NULL;
  WGPUTlasInstanceDesc *m_insts = (slices && n_movers)
      ? malloc((size_t)slices * n_movers * sizeof *m_insts) : NULL;
  uint32_t *m_boxes = exact_movers ? malloc((size_t)exact_movers * 8u * sizeof(uint32_t)) : NULL;
  if ((n_static && !s_insts) || (slices && n_movers && !m_insts) || (exact_movers && !m_boxes)) {
    free(s_insts); free(m_insts); free(m_boxes); free(blas_entries); free(blas_geoms);
    bs_pop(g);
    return "cannot allocate ray-query TLAS instances";
  }

  Box mover_union = empty_box();
  unsigned si = 0, mi = 0;
  for (unsigned j = 0; j < w->count; ++j) {
    const Object *o = w->objects + j;
    if (!o->mask || !a->meshes[o->mesh].blas) continue;
    if (!o->moves) {
      s_insts[si].blas = a->meshes[o->mesh].blas;
      pose_to_xform(o->open, 0.f, s_insts[si].transform);
      s_insts[si].customData = j;
      s_insts[si].mask = (uint8_t)(o->mask & 0xffu);
      ++si;
    } else {
      Box sb = swept_object_box(o, w->bank->meshes + o->mesh);
      mover_union.min = vmin(mover_union.min, sb.min);
      mover_union.max = vmax(mover_union.max, sb.max);
      if (exact_movers) {
        uint32_t *dst = m_boxes + (size_t)mi * 8u;
        dst[0] = f32_bits(sb.min.x); dst[1] = f32_bits(sb.min.y); dst[2] = f32_bits(sb.min.z);
        dst[3] = j;
        dst[4] = f32_bits(sb.max.x); dst[5] = f32_bits(sb.max.y); dst[6] = f32_bits(sb.max.z);
        dst[7] = 0u;
        ++mi;
      }
    }
  }

  float slice_step = 0.f;
  size_t m_inst_count = 0;
  if (slices && n_movers) {
    slice_step = fmaxf((mover_union.max.x - mover_union.min.x) + 0.5f, 1.f);
    int half_s = (int)(slices / 2u);
    for (unsigned sl = 0; sl < slices; ++sl) {
      float tt = ((float)sl + 0.5f) / (float)slices;
      float xoff = (float)((int)sl - half_s) * slice_step;
      for (unsigned j = 0; j < w->count; ++j) {
        const Object *o = w->objects + j;
        if (!o->mask || !o->moves || !a->meshes[o->mesh].blas) continue;
        m_insts[m_inst_count].blas = a->meshes[o->mesh].blas;
        pose_to_xform(at_time(o, tt), xoff, m_insts[m_inst_count].transform);
        m_insts[m_inst_count].customData = j;
        m_insts[m_inst_count].mask = (uint8_t)(o->mask & 0xffu);
        ++m_inst_count;
      }
    }
  }

  uint32_t want_s = n_static ? n_static : 1u;
  if (!a->static_tlas || a->static_cap < want_s) {
    if (a->static_tlas) wgpuTlasRelease(a->static_tlas);
    a->static_tlas = wgpuDeviceCreateTlas(g->device, want_s, 0);
    a->static_cap = a->static_tlas ? want_s : 0u;
  }
  if (m_inst_count && (!a->mover_tlas || a->mover_cap < m_inst_count)) {
    if (a->mover_tlas) wgpuTlasRelease(a->mover_tlas);
    a->mover_tlas = wgpuDeviceCreateTlas(g->device, (uint32_t)m_inst_count, 0);
    a->mover_cap = a->mover_tlas ? (uint32_t)m_inst_count : 0u;
  }
  if (!a->static_tlas || (m_inst_count && !a->mover_tlas)) {
    free(s_insts); free(m_insts); free(m_boxes); free(blas_entries); free(blas_geoms);
    bs_pop(g);
    return "cannot create ray-query TLAS";
  }

  WGPUTlasBuildEntry tlas_entries[2];
  size_t tlas_n = 0;
  tlas_entries[tlas_n++] = (WGPUTlasBuildEntry){
    .tlas = a->static_tlas,
    .instances = s_insts,
    .instanceCount = n_static,
  };
  if (m_inst_count) {
    tlas_entries[tlas_n++] = (WGPUTlasBuildEntry){
      .tlas = a->mover_tlas,
      .instances = m_insts,
      .instanceCount = m_inst_count,
    };
  }

  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->device, NULL);
  if (enc) {
    wgpuCommandEncoderBuildAccelerationStructures(enc, blas_entries, blas_build_n, tlas_entries, tlas_n);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (cb) {
      wgpuQueueSubmit(g->queue, 1, &cb);
      wgpuCommandBufferRelease(cb);
    }
  }
  free(s_insts); free(m_insts); free(blas_entries); free(blas_geoms);

  // Pack rqMap: 12-word header + draws obj offsets + mesh_ix + optional exact movers.
  size_t ix_base = 12u + w->count;
  size_t mover_base = ix_base + a->mesh_ix_len;
  size_t total_words = mover_base + (size_t)exact_movers * 8u;
  if (total_words < 16u) total_words = 16u;
  uint32_t *map = calloc(total_words, sizeof(uint32_t));
  if (!map) { free(m_boxes); bs_pop(g); return "cannot allocate ray-query map"; }
  if (n_movers) {
    map[0] = f32_bits(mover_union.min.x);
    map[1] = f32_bits(mover_union.min.y);
    map[2] = f32_bits(mover_union.min.z);
    map[4] = f32_bits(mover_union.max.x);
    map[5] = f32_bits(mover_union.max.y);
    map[6] = f32_bits(mover_union.max.z);
  }
  map[3] = slices;
  map[7] = f32_bits(slice_step);
  map[8] = exact_movers;
  map[9] = (uint32_t)mover_base;
  map[10] = n_static ? 1u : 0u;
  for (unsigned j = 0; j < w->count; ++j)
    map[12u + j] = (uint32_t)(ix_base + a->meshes[w->objects[j].mesh].ix_off);
  if (a->mesh_ix_len) memcpy(map + ix_base, a->mesh_ix, a->mesh_ix_len * sizeof(uint32_t));
  if (exact_movers) memcpy(map + mover_base, m_boxes, (size_t)exact_movers * 8u * sizeof(uint32_t));
  free(m_boxes);

  bool up_ok = bs_upload(g, &a->rq_map, map, total_words * sizeof(uint32_t));
  free(map);
  if (!up_ok || !bs_pop(g)) return "cannot build ray-query acceleration structures";

  // Append bindings 12 (rqMap), 13 (static tlas), and 14 (mover tlas when sliced).
  if (extra->count + (m_inst_count ? 3u : 2u) > 6u) return "too many wgpu extra bindings for ray_query";
  WGPUBindGroupEntry e_map = WGPU_BIND_GROUP_ENTRY_INIT;
  e_map.binding = 12;
  e_map.buffer = a->rq_map.handle;
  e_map.offset = 0;
  e_map.size = a->rq_map.size;
  extra->entries[extra->count++] = e_map;

  a->tlas_ext[0] = (WGPUBindGroupEntryTlas){
    .chain = { .next = NULL, .sType = (WGPUSType)WGPUSType_BindGroupEntryTlas },
    .tlas = a->static_tlas,
  };
  WGPUBindGroupEntry e_tlas = WGPU_BIND_GROUP_ENTRY_INIT;
  e_tlas.nextInChain = &a->tlas_ext[0].chain;
  e_tlas.binding = 13;
  extra->entries[extra->count++] = e_tlas;

  if (m_inst_count) {
    a->tlas_ext[1] = (WGPUBindGroupEntryTlas){
      .chain = { .next = NULL, .sType = (WGPUSType)WGPUSType_BindGroupEntryTlas },
      .tlas = a->mover_tlas,
    };
    WGPUBindGroupEntry e_mtlas = WGPU_BIND_GROUP_ENTRY_INIT;
    e_mtlas.nextInChain = &a->tlas_ext[1].chain;
    e_mtlas.binding = 14;
    extra->entries[extra->count++] = e_mtlas;
  }

  if (static_out) *static_out = n_static;
  if (mover_out) *mover_out = n_movers;
  if (slices_out) *slices_out = slices;
  return NULL;
}

void pt_accel_release(PtAccel *a) {
  if (!a) return;
  accel_clear_all(a);
  free(a);
}

#endif

#pragma GCC visibility pop
