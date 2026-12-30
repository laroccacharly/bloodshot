// Opt-in GPU OpenImageDenoise (OIDN 2.x) CUDA runtime for Linux
// (BLOODSHOT_DENOISE=oidn). Dynamically loads libOpenImageDenoise.so via dlopen
// and uses the CUDA device plugin exclusively; never silently falls back to CPU.
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "oidn.h"
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include "../../mac/linear_exr.h"
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#endif

#pragma GCC visibility push(hidden)

bool pt_oidn_enabled(void) {
  const char *v = getenv("BLOODSHOT_DENOISE");
  return v && strcmp(v, "oidn") == 0;
}

#ifdef _WIN32

const char *pt_oidn_denoise(Exposure *e, bool mist, bool allow_bypass) {
  (void)e; (void)mist; (void)allow_bypass;
  return "BLOODSHOT_DENOISE=oidn is not supported on this platform";
}
const char *pt_oidn_denoise_packed(Exposure *e, const void *c, const void *a, const void *n,
                                   const float *al, const V4 *bp, bool ab) {
  (void)e; (void)c; (void)a; (void)n; (void)al; (void)bp; (void)ab;
  return "BLOODSHOT_DENOISE=oidn is not supported on this platform";
}

#else

typedef struct OIDNDeviceImpl *OidnDevice;
typedef struct OIDNBufferImpl *OidnBuffer;
typedef struct OIDNFilterImpl *OidnFilter;

enum {
  PT_OIDN_DEVICE_CUDA = 3,
  PT_OIDN_ERROR_NONE = 0,
  PT_OIDN_ERROR_INVALID_ARGUMENT = 2,
  PT_OIDN_FORMAT_FLOAT3 = 3,
  PT_OIDN_FORMAT_HALF3 = 259,
  PT_OIDN_STORAGE_DEVICE = 2,
  PT_OIDN_QUALITY_FAST = 4,
  PT_OIDN_QUALITY_BALANCED = 5,
  PT_OIDN_QUALITY_HIGH = 6,
};

typedef enum {
  PT_OIDN_AUX_PREFILTER = 0,
  PT_OIDN_AUX_CLEAN = 1,
  PT_OIDN_AUX_NOISY = 2,
} PtOidnAuxMode;

typedef struct {
  bool ready, buf_f32, bound;
  PtOidnAuxMode aux_mode;
  int version, quality;
  void *lib;
  OidnDevice dev;
  OidnFilter filter, albedo_filter, normal_filter;
  OidnBuffer oidn_buf[3]; // color, albedo, normal
  void *host_buf[3];
  V4 *bypass_buf; // xyz = bypassed RGB (or x = -1 when filtered), w = alpha/var
  size_t buf_bytes, bypass_cap;
  uint32_t w, h;
  bool (*is_cuda_supported)(int);
  OidnDevice (*new_device)(int);
  void (*release_device)(OidnDevice);
  void (*commit_device)(OidnDevice);
  int (*get_device_error)(OidnDevice, const char **);
  int (*get_device_int)(OidnDevice, const char *);
  OidnBuffer (*new_buffer)(OidnDevice, size_t);
  OidnBuffer (*new_buffer_storage)(OidnDevice, size_t, int);
  void (*release_buffer)(OidnBuffer);
  void (*write_buffer)(OidnBuffer, size_t, size_t, const void *);
  void (*read_buffer)(OidnBuffer, size_t, size_t, void *);
  OidnFilter (*new_filter)(OidnDevice, const char *);
  void (*release_filter)(OidnFilter);
  void (*set_filter_image)(OidnFilter, const char *, OidnBuffer, int, size_t, size_t, size_t, size_t, size_t);
  void (*set_filter_bool)(OidnFilter, const char *, bool);
  void (*set_filter_int)(OidnFilter, const char *, int);
  void (*commit_filter)(OidnFilter);
  void (*execute_filter)(OidnFilter);
} PtOidnState;

static pthread_mutex_t g_oidn_mu = PTHREAD_MUTEX_INITIALIZER;
static PtOidnState g_oidn;
static _Thread_local char g_oidn_err[512];

static double oidn_now_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static PtOidnAuxMode oidn_aux_mode_env(bool mist) {
  const char *v = getenv("BLOODSHOT_DENOISE_AUX");
  if (!v || !v[0] || strcmp(v, "auto") == 0) return mist ? PT_OIDN_AUX_PREFILTER : PT_OIDN_AUX_CLEAN;
  if (strcmp(v, "prefilter") == 0) return PT_OIDN_AUX_PREFILTER;
  return strcmp(v, "noisy") == 0 ? PT_OIDN_AUX_NOISY : PT_OIDN_AUX_CLEAN;
}

static const char *oidn_aux_mode_name(PtOidnAuxMode m) {
  return m == PT_OIDN_AUX_CLEAN ? "clean" : (m == PT_OIDN_AUX_NOISY ? "noisy" : "prefilter");
}

static bool oidn_use_f32_env(void) {
  const char *v = getenv("BLOODSHOT_DENOISE_F32");
  return v && strcmp(v, "1") == 0;
}

static int oidn_quality_env(void) {
  const char *v = getenv("BLOODSHOT_DENOISE_QUALITY");
  if (v && strcmp(v, "balanced") == 0) return PT_OIDN_QUALITY_BALANCED;
  if (v && strcmp(v, "fast") == 0) return PT_OIDN_QUALITY_FAST;
  return PT_OIDN_QUALITY_HIGH;
}

static int oidn_aux_quality(int q) {
  return q > PT_OIDN_QUALITY_FAST ? q - 1 : PT_OIDN_QUALITY_FAST;
}

static const char *oidn_quality_name(int q) {
  if (q == PT_OIDN_QUALITY_FAST) return "fast";
  if (q == PT_OIDN_QUALITY_BALANCED) return "balanced";
  return q == PT_OIDN_QUALITY_HIGH ? "high" : "default";
}

static bool oidn_check_err(const char *what) {
  const char *msg = NULL;
  int code = g_oidn.get_device_error(g_oidn.dev, &msg);
  if (code == PT_OIDN_ERROR_NONE) return true;
  snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn %s failed (code %d): %s",
           what, code, msg ? msg : "unknown error");
  return false;
}

static bool oidn_set_quality(OidnFilter f, int quality) {
  if (!g_oidn.set_filter_int || !f || (g_oidn.version > 0 && g_oidn.version < 20100)) return true;
  g_oidn.set_filter_int(f, "quality", quality);
  const char *msg = NULL;
  int code = g_oidn.get_device_error(g_oidn.dev, &msg);
  if (code == PT_OIDN_ERROR_NONE || code == PT_OIDN_ERROR_INVALID_ARGUMENT) return true;
  snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn oidnSetFilterInt(quality) failed (code %d): %s",
           code, msg ? msg : "unknown error");
  return false;
}

static void oidn_release_bufs(void) {
  for (int i = 0; i < 3; ++i) {
    if (g_oidn.release_buffer && g_oidn.oidn_buf[i]) g_oidn.release_buffer(g_oidn.oidn_buf[i]);
    g_oidn.oidn_buf[i] = NULL;
    free(g_oidn.host_buf[i]);
    g_oidn.host_buf[i] = NULL;
  }
  free(g_oidn.bypass_buf);
  g_oidn.bypass_buf = NULL;
  g_oidn.buf_bytes = g_oidn.bypass_cap = 0;
  g_oidn.w = g_oidn.h = 0;
  g_oidn.bound = false;
}

static bool oidn_new_rt_filter(OidnFilter *slot, bool hdr, int quality, const char *label) {
  if (*slot) return true;
  OidnFilter f = g_oidn.new_filter(g_oidn.dev, "RT");
  if (!oidn_check_err(label) || !f) {
    if (!g_oidn_err[0]) strcpy(g_oidn_err, "BLOODSHOT_DENOISE=oidn: oidnNewFilter(RT) returned NULL");
    return false;
  }
  g_oidn.set_filter_bool(f, "hdr", hdr);
  if (!oidn_check_err("oidnSetFilterBool(hdr)") || !oidn_set_quality(f, quality)) {
    g_oidn.release_filter(f);
    return false;
  }
  *slot = f;
  return true;
}

static bool oidn_has_cuda_plugin(void *lib) {
  void *sym = lib ? dlsym(lib, "oidnNewDevice") : NULL;
  Dl_info info;
  if (!sym || !dladdr(sym, &info) || !info.dli_fname) return false;
  const char *slash = strrchr(info.dli_fname, '/');
  size_t dir_len = slash ? (size_t)(slash - info.dli_fname) : 0;
  if (dir_len == 0 || dir_len >= PATH_MAX) return false;
  char dir[PATH_MAX];
  memcpy(dir, info.dli_fname, dir_len);
  dir[dir_len] = '\0';
  DIR *d = opendir(dir);
  if (!d) return false;
  bool found = false;
  for (struct dirent *ent = readdir(d); ent && !found; ent = readdir(d))
    found = strncmp(ent->d_name, "libOpenImageDenoise_device_cuda", 31) == 0 && strstr(ent->d_name, ".so");
  closedir(d);
  return found;
}

static void *oidn_open_so(void) {
  const char *env = getenv("BLOODSHOT_OIDN_LIB");
  if (env && env[0] != '\0') {
    void *lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      const char *dl = dlerror();
      snprintf(g_oidn_err, sizeof g_oidn_err,
               "BLOODSHOT_DENOISE=oidn failed to load BLOODSHOT_OIDN_LIB='%s': %s",
               env, dl ? dl : "dlopen failed");
    }
    return lib;
  }
  char home_buf[2][PATH_MAX];
  const char *paths[6];
  size_t n_paths = 0;
  const char *home = getenv("HOME");
  if (home && home[0] != '\0') {
    static const char *const rel[2] = { "oidn", "oidn-2.5.1" };
    for (int i = 0; i < 2; ++i) {
      int n = snprintf(home_buf[i], PATH_MAX, "%s/.local/opt/%s/lib/libOpenImageDenoise.so", home, rel[i]);
      if (n > 0 && (size_t)n < PATH_MAX) paths[n_paths++] = home_buf[i];
    }
  }
  paths[n_paths++] = "/usr/local/lib/libOpenImageDenoise.so";
  paths[n_paths++] = "/usr/lib/libOpenImageDenoise.so";
  paths[n_paths++] = "libOpenImageDenoise.so";
  const char *cpu_only = NULL;
  for (size_t i = 0; i < n_paths; ++i) {
    void *cand = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
    if (!cand) continue;
    if (oidn_has_cuda_plugin(cand)) return cand;
    if (!cpu_only) cpu_only = paths[i];
    dlclose(cand);
  }
  if (cpu_only) {
    snprintf(g_oidn_err, sizeof g_oidn_err,
             "BLOODSHOT_DENOISE=oidn found only a CPU-only OIDN at '%s' "
             "(missing libOpenImageDenoise_device_cuda*.so); "
             "run ./scripts/install-oidn.sh to install CUDA-enabled OIDN or set BLOODSHOT_OIDN_LIB",
             cpu_only);
  } else {
    snprintf(g_oidn_err, sizeof g_oidn_err,
             "BLOODSHOT_DENOISE=oidn could not find libOpenImageDenoise.so "
             "(run ./scripts/install-oidn.sh on Linux x86-64 or set BLOODSHOT_OIDN_LIB)");
  }
  return NULL;
}

static bool oidn_load_lib(void) {
  void *lib = oidn_open_so();
  if (!lib) return false;
  const struct { void *dst; const char *name; bool req; } syms[] = {
    { &g_oidn.is_cuda_supported, "oidnIsCUDADeviceSupported", false },
    { &g_oidn.get_device_int, "oidnGetDeviceInt", false },
    { &g_oidn.set_filter_int, "oidnSetFilterInt", false },
    { &g_oidn.new_buffer_storage, "oidnNewBufferWithStorage", false },
    { &g_oidn.new_device, "oidnNewDevice", true },
    { &g_oidn.release_device, "oidnReleaseDevice", true },
    { &g_oidn.commit_device, "oidnCommitDevice", true },
    { &g_oidn.get_device_error, "oidnGetDeviceError", true },
    { &g_oidn.new_buffer, "oidnNewBuffer", true },
    { &g_oidn.release_buffer, "oidnReleaseBuffer", true },
    { &g_oidn.write_buffer, "oidnWriteBuffer", true },
    { &g_oidn.read_buffer, "oidnReadBuffer", true },
    { &g_oidn.new_filter, "oidnNewFilter", true },
    { &g_oidn.release_filter, "oidnReleaseFilter", true },
    { &g_oidn.set_filter_image, "oidnSetFilterImage", true },
    { &g_oidn.set_filter_bool, "oidnSetFilterBool", true },
    { &g_oidn.commit_filter, "oidnCommitFilter", true },
    { &g_oidn.execute_filter, "oidnExecuteFilter", true },
  };
  for (size_t i = 0; i < sizeof syms / sizeof syms[0]; ++i) {
    void *p = dlsym(lib, syms[i].name);
    if (!p && syms[i].req) {
      snprintf(g_oidn_err, sizeof g_oidn_err,
               "BLOODSHOT_DENOISE=oidn: missing required symbol '%s'", syms[i].name);
      g_oidn = (PtOidnState){0};
      dlclose(lib);
      return false;
    }
    memcpy(syms[i].dst, &p, sizeof p);
  }
  g_oidn.lib = lib;
  return true;
}

static bool oidn_ensure_prefilters(int aux_quality) {
  return oidn_new_rt_filter(&g_oidn.albedo_filter, false, aux_quality, "oidnNewFilter(RT/albedo)") &&
         oidn_new_rt_filter(&g_oidn.normal_filter, false, aux_quality, "oidnNewFilter(RT/normal)");
}

static bool oidn_ensure_ready(bool mist, bool log_info, double *init_ms) {
  double t0 = log_info ? oidn_now_ms() : 0.0;
  bool f32 = oidn_use_f32_env();
  PtOidnAuxMode aux_mode = oidn_aux_mode_env(mist);
  int quality = oidn_quality_env();
  int aux_quality = oidn_aux_quality(quality);
  if (g_oidn.ready) {
    if (aux_mode == PT_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(aux_quality)) return false;
    if (log_info) *init_ms += oidn_now_ms() - t0;
    return true;
  }
  if (!oidn_load_lib()) return false;
  const char *cpu_hint = !oidn_has_cuda_plugin(g_oidn.lib)
      ? " (missing libOpenImageDenoise_device_cuda*.so — CPU-only build; run ./scripts/install-oidn.sh)" : "";
  if (g_oidn.is_cuda_supported && !g_oidn.is_cuda_supported(0)) {
    snprintf(g_oidn_err, sizeof g_oidn_err,
             "BLOODSHOT_DENOISE=oidn: CUDA device 0 is not supported by OIDN%s", cpu_hint);
    goto fail;
  }
  g_oidn.dev = g_oidn.new_device(PT_OIDN_DEVICE_CUDA);
  if (!g_oidn.dev) {
    const char *msg = NULL;
    int code = g_oidn.get_device_error(NULL, &msg);
    snprintf(g_oidn_err, sizeof g_oidn_err,
             "BLOODSHOT_DENOISE=oidn: failed to create CUDA device (code %d): %s%s",
             code, msg ? msg : "unknown error", cpu_hint);
    goto fail;
  }
  g_oidn.commit_device(g_oidn.dev);
  if (!oidn_check_err("oidnCommitDevice")) goto fail;
  g_oidn.version = g_oidn.get_device_int ? g_oidn.get_device_int(g_oidn.dev, "version") : 0;
  if (!oidn_new_rt_filter(&g_oidn.filter, true, quality, "oidnNewFilter(RT)")) goto fail;
  g_oidn.set_filter_bool(g_oidn.filter, "cleanAux", aux_mode != PT_OIDN_AUX_NOISY);
  if (!oidn_check_err("oidnSetFilterBool(cleanAux)")) goto fail;
  if (aux_mode == PT_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(aux_quality)) goto fail;
  g_oidn.aux_mode = aux_mode;
  g_oidn.quality = quality;
  g_oidn.buf_f32 = f32;
  g_oidn.ready = true;
  if (log_info) {
    *init_ms += oidn_now_ms() - t0;
    int ver = g_oidn.version;
    fprintf(stderr, "trace: oidn initialized (CUDA, OIDN %d.%d.%d, aux=%s, f32=%d, quality=%s)\n",
            ver / 10000, (ver / 100) % 100, ver % 100, oidn_aux_mode_name(aux_mode), f32 ? 1 : 0,
            g_oidn.set_filter_int ? oidn_quality_name(quality) : "default");
  }
  return true;
fail:
  OidnFilter fs[3] = { g_oidn.albedo_filter, g_oidn.normal_filter, g_oidn.filter };
  for (int i = 0; i < 3; ++i) if (fs[i]) g_oidn.release_filter(fs[i]);
  if (g_oidn.dev) g_oidn.release_device(g_oidn.dev);
  if (g_oidn.lib) dlclose(g_oidn.lib);
  g_oidn = (PtOidnState){0};
  return false;
}

static bool oidn_ensure_bufs(uint32_t w, uint32_t h, bool f32, bool *rebound) {
  size_t px_bytes = f32 ? 3u * sizeof(float) : 3u * sizeof(BsHalf);
  size_t n = (size_t)w * (size_t)h;
  size_t need = n * px_bytes;
  if (g_oidn.buf_f32 == f32 && g_oidn.buf_bytes >= need && g_oidn.bypass_cap >= n &&
      g_oidn.oidn_buf[0] && g_oidn.oidn_buf[1] && g_oidn.oidn_buf[2] &&
      g_oidn.host_buf[0] && g_oidn.host_buf[1] && g_oidn.host_buf[2] && g_oidn.bypass_buf) {
    return true;
  }
  oidn_release_bufs();
  g_oidn.bypass_buf = malloc(n * sizeof(V4));
  if (!g_oidn.bypass_buf) {
    strcpy(g_oidn_err, "BLOODSHOT_DENOISE=oidn: host scratch buffer allocation failed");
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    g_oidn.host_buf[i] = malloc(need);
    if (!g_oidn.host_buf[i]) {
      oidn_release_bufs();
      strcpy(g_oidn_err, "BLOODSHOT_DENOISE=oidn: host buffer allocation failed");
      return false;
    }
    g_oidn.oidn_buf[i] = g_oidn.new_buffer_storage
        ? g_oidn.new_buffer_storage(g_oidn.dev, need, PT_OIDN_STORAGE_DEVICE)
        : g_oidn.new_buffer(g_oidn.dev, need);
    if (!oidn_check_err("oidnNewBuffer") || !g_oidn.oidn_buf[i]) {
      if (!g_oidn_err[0]) strcpy(g_oidn_err, "BLOODSHOT_DENOISE=oidn: oidnNewBuffer failed");
      oidn_release_bufs();
      return false;
    }
  }
  g_oidn.buf_f32 = f32;
  g_oidn.buf_bytes = need;
  g_oidn.bypass_cap = n;
  *rebound = true;
  return true;
}

static bool oidn_bind_inplace(OidnFilter f, const char *name, OidnBuffer buf, int fmt,
                              uint32_t w, uint32_t h, size_t px, int quality, const char *label) {
  if (!oidn_set_quality(f, quality)) return false;
  size_t row = (size_t)w * px;
  g_oidn.set_filter_image(f, name, buf, fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(f, "output", buf, fmt, w, h, 0, px, row);
  g_oidn.commit_filter(f);
  return oidn_check_err(label);
}

static bool oidn_bind_guided(uint32_t w, uint32_t h, int fmt, size_t px,
                             PtOidnAuxMode aux_mode, int quality) {
  size_t row = (size_t)w * px;
  if (!oidn_set_quality(g_oidn.filter, quality)) return false;
  g_oidn.set_filter_bool(g_oidn.filter, "cleanAux", aux_mode != PT_OIDN_AUX_NOISY);
  g_oidn.set_filter_image(g_oidn.filter, "color", g_oidn.oidn_buf[0], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "albedo", g_oidn.oidn_buf[1], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "normal", g_oidn.oidn_buf[2], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "output", g_oidn.oidn_buf[0], fmt, w, h, 0, px, row);
  g_oidn.commit_filter(g_oidn.filter);
  if (!oidn_check_err("oidnCommitFilter")) return false;
  if (aux_mode != PT_OIDN_AUX_PREFILTER) return true;
  if (!g_oidn.albedo_filter || !g_oidn.normal_filter) {
    strcpy(g_oidn_err, "BLOODSHOT_DENOISE=oidn: prefilter handle unavailable");
    return false;
  }
  int aux_q = oidn_aux_quality(quality);
  return oidn_bind_inplace(g_oidn.albedo_filter, "albedo", g_oidn.oidn_buf[1], fmt, w, h, px, aux_q,
                           "oidnCommitFilter(albedo)") &&
         oidn_bind_inplace(g_oidn.normal_filter, "normal", g_oidn.oidn_buf[2], fmt, w, h, px, aux_q,
                           "oidnCommitFilter(normal)");
}

static inline V oidn_fin3(V v) { return (V){ isfinite(v.x) ? v.x : 0.f, isfinite(v.y) ? v.y : 0.f, isfinite(v.z) ? v.z : 0.f }; }
static inline V oidn_clamp3(V v, float a, float b) { return (V){ bound(v.x, a, b), bound(v.y, a, b), bound(v.z, a, b) }; }
static inline float oidn_luma3(V c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
static inline void oidn_sort_asc(float *v, unsigned n) {
  for (unsigned i = 1; i < n; ++i) {
    float key = v[i]; unsigned j = i;
    while (j > 0 && v[j - 1] > key) { v[j] = v[j - 1]; --j; }
    v[j] = key;
  }
}
static inline float oidn_sorted_median(const float *v, unsigned n) {
  unsigned m = n >> 1;
  return (n & 1u) ? v[m] : 0.5f * (v[m - 1] + v[m]);
}
static inline V oidn_read_lit(const Exposure *e, bool split, size_t idx) {
  V d = oidn_fin3(e->output[idx].xyz);
  if (split) d += oidn_fin3(e->glossy[idx].xyz);
  return oidn_clamp3(oidn_fin3(d), 0.f, 65000.f);
}

static inline void oidn_store3(void *buf, size_t idx, V v, bool f32) {
  if (f32) { float *p = (float *)buf + 3u * idx; p[0] = v.x; p[1] = v.y; p[2] = v.z; }
  else {
    BsHalf *p = (BsHalf *)buf + 3u * idx;
    p[0] = bs_half_from_float(v.x); p[1] = bs_half_from_float(v.y); p[2] = bs_half_from_float(v.z);
  }
}
static inline V oidn_load3(const void *buf, size_t idx, bool f32) {
  if (f32) { const float *p = (const float *)buf + 3u * idx; return (V){ p[0], p[1], p[2] }; }
  const BsHalf *p = (const BsHalf *)buf + 3u * idx;
  return (V){ bs_float_from_half(p[0]), bs_float_from_half(p[1]), bs_float_from_half(p[2]) };
}
#if defined(__x86_64__)
__attribute__((target("f16c")))
static inline void oidn_store3_f16c(void *buf, size_t idx, V v) {
  BsHalf *p = (BsHalf *)buf + 3u * idx;
  uint64_t pk = (uint64_t)_mm_cvtsi128_si64(_mm_cvtps_ph(_mm_set_ps(0.f, v.z, v.y, v.x), _MM_FROUND_TO_NEAREST_INT));
  p[0] = (BsHalf)(pk & 0xffffu); p[1] = (BsHalf)((pk >> 16) & 0xffffu); p[2] = (BsHalf)((pk >> 32) & 0xffffu);
}
__attribute__((target("f16c")))
static inline V oidn_load3_f16c(const void *buf, size_t idx) {
  const BsHalf *p = (const BsHalf *)buf + 3u * idx;
  uint64_t pk = (uint64_t)p[0] | ((uint64_t)p[1] << 16) | ((uint64_t)p[2] << 32);
  float out[4];
  _mm_storeu_ps(out, _mm_cvtph_ps(_mm_cvtsi64_si128((long long)pk)));
  return (V){ out[0], out[1], out[2] };
}
#endif

typedef struct {
  Exposure *e;
  void *color, *albedo, *normal;
  V4 *bypass;
  const float *alpha;
  const V4 *bypass_ro;
  bool split, mist, allow_bypass, f32;
} OidnPackJob;

static inline V oidn_pack_pixel(const OidnPackJob *job, unsigned row_idx, unsigned x,
                                V *alb_out, V *n_out, V4 *bp_out) {
  const Exposure *e = job->e;
  const unsigned ox = e->roi_x, oy = e->roi_y, rw = e->roi_w, rh = e->roi_h, fw = e->width;
  const size_t sidx = (size_t)(oy + row_idx) * fw + (ox + x);
  const V4 d = e->output[sidx];
  const Guide *gp = &e->guide[sidx];
  const V alb_raw = oidn_fin3(gp->tint);
  V lit = oidn_read_lit(e, job->split, sidx);
  bool var_finite;
  float alpha;
  if (job->split) {
    const V4 s = e->glossy[sidx];
    var_finite = isfinite(d.w) && isfinite(s.w);
    alpha = (isfinite(d.w) ? d.w : 0.f) + (isfinite(s.w) ? s.w : 0.f);
  } else {
    var_finite = isfinite(d.w);
    alpha = isfinite(d.w) ? d.w : 1.f;
  }
  // 3x3 luminance-MAD firefly clamp matching src/mac/pathtrace_resolve_mac.m.
  // Because cap >= second_max, cy > cap is impossible once two neighbors are >= cy.
  const bool center_emitter = !job->mist && isfinite(gp->rough) && gp->rough < -0.99f;
  const float cy = oidn_luma3(lit);
  if (!center_emitter && cy > 0.4f && rw >= 2u && rh >= 2u) {
    float ys[8];
    unsigned cnt = 0, ge = 0;
    const int y0 = row_idx > 0u ? (int)row_idx - 1 : 0, y1 = row_idx + 1u < rh ? (int)row_idx + 1 : (int)rh - 1;
    const int x0 = x > 0u ? (int)x - 1 : 0, x1 = x + 1u < rw ? (int)x + 1 : (int)rw - 1;
    for (int qy = y0; qy <= y1 && ge < 2u; ++qy) {
      const size_t rbase = (size_t)(oy + (unsigned)qy) * fw + ox;
      for (int qx = x0; qx <= x1; ++qx) {
        if ((unsigned)qx == x && (unsigned)qy == row_idx) continue;
        size_t nidx = rbase + (unsigned)qx;
        const float nrough = e->guide[nidx].rough;
        if (!job->mist && isfinite(nrough) && nrough < -0.99f) continue;
        float ny = oidn_luma3(oidn_read_lit(e, job->split, nidx));
        if (ny >= cy && ++ge >= 2u) break;
        ys[cnt++] = ny;
      }
    }
    if (ge < 2u && cnt >= 3u) {
      oidn_sort_asc(ys, cnt);
      float med = oidn_sorted_median(ys, cnt), second_max = ys[cnt - 2u], ds[8];
      for (unsigned i = 0; i < cnt; ++i) ds[i] = fabsf(ys[i] - med);
      oidn_sort_asc(ds, cnt);
      float cap = hi(med + 8.f * hi(1.4826f * oidn_sorted_median(ds, cnt), 0.05f + 0.25f * med), second_max);
      if (cy > cap) lit *= (cap / cy);
    }
  }
  const float mean2 = dot(lit, lit) * (1.f / 3.f);
  const bool single_id = gp->id != UINT32_MAX && gp->id != UINT32_MAX - 1u && gp->id != UINT32_MAX - 2u;
  const bool bypass = job->allow_bypass && center_emitter && single_id && gp->rough < -0.999f &&
      finite3(gp->normal) && isfinite(gp->z) && dot(gp->normal, gp->normal) < 1e-8f &&
      gp->z > 0.f && gp->z < 10000.f && var_finite && alpha >= 0.f && alpha < 64900.f &&
      alpha <= 1e-4f * mean2;
  const V col = oidn_clamp3(oidn_fin3(lit), 0.f, 65000.f);
  V oidn_col = col, oidn_alb = oidn_clamp3(alb_raw, 0.f, 1.f), oidn_n = gp->normal;
  if (bypass) {
    float rs[8], gs[8], bs[8];
    V sum_alb = rgb(0), sum_n = rgb(0);
    unsigned cnt = 0;
    bool has_partial = false;
    for (int dy = -1; dy <= 1 && !has_partial; ++dy) {
      int qy = (int)row_idx + dy;
      if (qy < 0 || (unsigned)qy >= rh) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) continue;
        int qx = (int)x + dx;
        if (qx < 0 || (unsigned)qx >= rw) continue;
        size_t nidx = (size_t)(oy + (unsigned)qy) * fw + (ox + (unsigned)qx);
        const Guide *ng = &e->guide[nidx];
        if (isfinite(ng->rough) && ng->rough < -0.99f) continue;
        if (!isfinite(ng->rough) || ng->rough < 0.f || !finite3(ng->normal) ||
            ng->normal.z < -1.25f || dot(ng->normal, ng->normal) < 0.9f ||
            ng->id == UINT32_MAX - 1u) { has_partial = true; break; }
        V nc = oidn_read_lit(e, job->split, nidx);
        rs[cnt] = nc.x; gs[cnt] = nc.y; bs[cnt] = nc.z;
        sum_alb += oidn_clamp3(oidn_fin3(ng->tint), 0.f, 1.f);
        sum_n += ng->normal;
        ++cnt;
      }
    }
    if (!has_partial && cnt > 0u) {
      oidn_sort_asc(rs, cnt); oidn_sort_asc(gs, cnt); oidn_sort_asc(bs, cnt);
      oidn_col = v3(oidn_sorted_median(rs, cnt), oidn_sorted_median(gs, cnt), oidn_sorted_median(bs, cnt));
      float inv_cnt = 1.f / (float)cnt;
      oidn_alb = sum_alb * inv_cnt;
      oidn_n = sum_n * inv_cnt;
    }
  }
  V n = oidn_n;
  if (!finite3(n) || n.z < -1.25f) n = rgb(0);
  else {
    float len = sqrtf(dot(n, n));
    if (len > 1.f) n /= len;
    n = oidn_clamp3(n, -1.f, 1.f);
  }
  alpha = bound(isfinite(alpha) ? alpha : 1.f, 0.f, 65000.f);
  *alb_out = oidn_alb; *n_out = n;
  *bp_out = bypass ? (V4){ col.x, col.y, col.z, alpha } : (V4){ -1.f, 0.f, 0.f, alpha };
  return oidn_col;
}

#if defined(__x86_64__)
__attribute__((target("f16c")))
static void oidn_pack_row_f16c(void *ctx, unsigned row_idx) {
  const OidnPackJob *job = ctx;
  const unsigned rw = job->e->roi_w;
  const size_t base = (size_t)row_idx * rw;
  for (unsigned x = 0; x < rw; ++x) {
    V alb, n; V4 bp;
    V col = oidn_pack_pixel(job, row_idx, x, &alb, &n, &bp);
    size_t didx = base + x;
    oidn_store3_f16c(job->color, didx, col); oidn_store3_f16c(job->albedo, didx, alb);
    oidn_store3_f16c(job->normal, didx, n); job->bypass[didx] = bp;
  }
}

__attribute__((target("f16c")))
static void oidn_unpack_row_f16c(void *ctx, unsigned row_idx) {
  const OidnPackJob *job = ctx;
  Exposure *e = job->e;
  const unsigned ox = e->roi_x, oy = e->roi_y, rw = e->roi_w, fw = e->width;
  const size_t sbase = (size_t)(oy + row_idx) * fw + ox, dbase = (size_t)row_idx * rw;
  const V4 *bp = job->bypass_ro ? job->bypass_ro : job->bypass;
  for (unsigned x = 0; x < rw; ++x) {
    float a;
    if (bp) {
      const V4 saved = bp[dbase + x];
      if (job->allow_bypass && saved.x >= 0.f) { e->output[sbase + x] = saved; continue; }
      a = saved.w;
    } else a = job->alpha[dbase + x];
    V c = oidn_clamp3(oidn_fin3(oidn_load3_f16c(job->color, dbase + x)), 0.f, 65000.f);
    e->output[sbase + x] = (V4){ c.x, c.y, c.z, a };
  }
}
#endif

static void oidn_pack_row(void *ctx, unsigned row_idx) {
  const OidnPackJob *job = ctx;
  const unsigned rw = job->e->roi_w;
  const size_t base = (size_t)row_idx * rw;
  for (unsigned x = 0; x < rw; ++x) {
    V alb, n; V4 bp;
    V col = oidn_pack_pixel(job, row_idx, x, &alb, &n, &bp);
    size_t didx = base + x;
    oidn_store3(job->color, didx, col, job->f32); oidn_store3(job->albedo, didx, alb, job->f32);
    oidn_store3(job->normal, didx, n, job->f32); job->bypass[didx] = bp;
  }
}

static void oidn_unpack_row(void *ctx, unsigned row_idx) {
  const OidnPackJob *job = ctx;
  Exposure *e = job->e;
  const unsigned ox = e->roi_x, oy = e->roi_y, rw = e->roi_w, fw = e->width;
  const size_t sbase = (size_t)(oy + row_idx) * fw + ox, dbase = (size_t)row_idx * rw;
  const V4 *bp = job->bypass_ro ? job->bypass_ro : job->bypass;
  for (unsigned x = 0; x < rw; ++x) {
    float a;
    if (bp) {
      const V4 saved = bp[dbase + x];
      if (job->allow_bypass && saved.x >= 0.f) { e->output[sbase + x] = saved; continue; }
      a = saved.w;
    } else a = job->alpha[dbase + x];
    V c = oidn_clamp3(oidn_fin3(oidn_load3(job->color, dbase + x, job->f32)), 0.f, 65000.f);
    e->output[sbase + x] = (V4){ c.x, c.y, c.z, a };
  }
}

static const char *oidn_run(Exposure *e, bool mist, bool allow_bypass, const void *pre_c,
                            const void *pre_a, const void *pre_n, const float *pre_alpha,
                            const V4 *pre_bp) {
  if (!e || !e->output || (!pre_c && !e->guide) || !e->roi_w || !e->roi_h)
    return "BLOODSHOT_DENOISE=oidn: invalid exposure or guide buffer";
  pthread_mutex_lock(&g_oidn_mu);
  g_oidn_err[0] = '\0';
  const bool log_info = getenv("BLOODSHOT_GPU_INFO") != NULL;
  double init_ms = 0.0;
  const char *err = NULL;
  if (!oidn_ensure_ready(mist, log_info, &init_ms)) { err = g_oidn_err; goto done; }
  const double t_bind0 = log_info ? oidn_now_ms() : 0.0;
  const uint32_t w = e->roi_w, h = e->roi_h;
  const bool f32 = pre_c ? false : oidn_use_f32_env();
  const int fmt = f32 ? PT_OIDN_FORMAT_FLOAT3 : PT_OIDN_FORMAT_HALF3;
  const size_t px_bytes = f32 ? 3u * sizeof(float) : 3u * sizeof(BsHalf);
  const int quality = oidn_quality_env();
  const PtOidnAuxMode aux_mode = oidn_aux_mode_env(mist);
  bool rebound = false;
  if (!oidn_ensure_bufs(w, h, f32, &rebound)) { err = g_oidn_err; goto done; }
  if (rebound || !g_oidn.bound || g_oidn.w != w || g_oidn.h != h ||
      g_oidn.aux_mode != aux_mode || g_oidn.quality != quality) {
    g_oidn.bound = oidn_bind_guided(w, h, fmt, px_bytes, aux_mode, quality);
    g_oidn.w = g_oidn.bound ? w : 0u; g_oidn.h = g_oidn.bound ? h : 0u;
    if (!g_oidn.bound) { err = g_oidn_err; goto done; }
    g_oidn.aux_mode = aux_mode; g_oidn.quality = quality;
  }
  if (log_info) init_ms += oidn_now_ms() - t_bind0;
  const double t_pack0 = log_info ? oidn_now_ms() : 0.0;
  const bool split = !pre_c && e->has_glossy && e->glossy != NULL;
  OidnPackJob job = {
    .e = e, .color = g_oidn.host_buf[0], .albedo = g_oidn.host_buf[1], .normal = g_oidn.host_buf[2],
    .bypass = pre_c ? NULL : g_oidn.bypass_buf, .alpha = pre_alpha, .bypass_ro = pre_bp,
    .split = split, .mist = mist, .allow_bypass = allow_bypass, .f32 = f32,
  };
  void (*pack_fn)(void *, unsigned) = oidn_pack_row;
  void (*unpack_fn)(void *, unsigned) = oidn_unpack_row;
#if defined(__x86_64__)
  if (!f32 && __builtin_cpu_supports("f16c")) { pack_fn = oidn_pack_row_f16c; unpack_fn = oidn_unpack_row_f16c; }
#endif
  if (!pre_c) bs_rows(h, pack_fn, &job);
  const double t_xfer0 = log_info ? oidn_now_ms() : 0.0;
  const size_t bytes = (size_t)w * (size_t)h * px_bytes;
  const void *srcs[3] = {
    pre_c ? pre_c : g_oidn.host_buf[0], pre_a ? pre_a : g_oidn.host_buf[1], pre_n ? pre_n : g_oidn.host_buf[2]
  };
  for (int i = 0; i < 3; ++i) g_oidn.write_buffer(g_oidn.oidn_buf[i], 0, bytes, srcs[i]);
  if (!oidn_check_err("oidnWriteBuffer")) { err = g_oidn_err; goto done; }
  const double t_exec0 = log_info ? oidn_now_ms() : 0.0;
  if (aux_mode == PT_OIDN_AUX_PREFILTER) {
    g_oidn.execute_filter(g_oidn.albedo_filter);
    if (!oidn_check_err("oidnExecuteFilter(albedo)")) { err = g_oidn_err; goto done; }
    g_oidn.execute_filter(g_oidn.normal_filter);
    if (!oidn_check_err("oidnExecuteFilter(normal)")) { err = g_oidn_err; goto done; }
  }
  g_oidn.execute_filter(g_oidn.filter);
  if (!oidn_check_err("oidnExecuteFilter")) { err = g_oidn_err; goto done; }
  const double t_read0 = log_info ? oidn_now_ms() : 0.0;
  g_oidn.read_buffer(g_oidn.oidn_buf[0], 0, bytes, g_oidn.host_buf[0]);
  if (!oidn_check_err("oidnReadBuffer")) { err = g_oidn_err; goto done; }
  const double t_unpack0 = log_info ? oidn_now_ms() : 0.0;
  bs_rows(h, unpack_fn, &job);
  if (log_info) {
    const double t_end = oidn_now_ms();
    const double pack_ms = (t_xfer0 - t_pack0) + (t_end - t_unpack0);
    const double xfer_ms = (t_exec0 - t_xfer0) + (t_unpack0 - t_read0);
    const double exec_ms = t_read0 - t_exec0;
    fprintf(stderr, "trace: oidn %ux%u %.2f ms (oidn_ms=%.2f, oidn_init_ms=%.2f, oidn_exec_ms=%.2f, "
            "pack_ms=%.2f, xfer_ms=%.2f, split=%d, aux=%s, quality=%s, f32=%d)\n",
            w, h, exec_ms, init_ms + (t_end - t_pack0), init_ms, exec_ms, pack_ms, xfer_ms,
            split ? 1 : 0, oidn_aux_mode_name(aux_mode), oidn_quality_name(quality), f32 ? 1 : 0);
  }
done:
  pthread_mutex_unlock(&g_oidn_mu);
  return err;
}
const char *pt_oidn_denoise(Exposure *e, bool mist, bool allow_bypass) {
  return oidn_run(e, mist, allow_bypass, NULL, NULL, NULL, NULL, NULL);
}
const char *pt_oidn_denoise_packed(Exposure *e, const void *c, const void *a, const void *n,
                                   const float *al, const V4 *bp, bool ab) {
  return oidn_run(e, false, ab, c, a, n, al, bp);
}

#endif

#pragma GCC visibility pop
