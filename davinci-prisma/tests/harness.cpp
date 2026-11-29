// Offline test harness: compiles the generated Fuse kernel and the generated
// DCTL on the CPU (emulating Fusion DVIP / Resolve DCTL builtins) and renders
// a PFM-free binary float image (raw RGB float32) for inspection.
//
//   harness <fuse|dctl> in.raw W H out.raw [key=value ...]
//   keys: kernel field names (fuse) or DCTL UI names without the p_ (dctl)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
static inline float3 to_float3(float a, float b, float c) { return {a, b, c}; }
static inline float3 make_float3(float a, float b, float c) { return {a, b, c}; }
static inline float4 to_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

#define __DEVICE__ static inline
#define _fminf fminf
#define _fmaxf fmaxf
#define _sqrtf sqrtf
#define _sinf sinf
#define _cosf cosf
#define _expf expf
#define _powf powf
#define _fabs fabsf
#define _floor floorf
#define _atan2f atan2f

struct Img { int w, h; std::vector<float> rgba; };
static Img g_src, g_dst;

#if defined(TEST_FUSE)
// ---- Fusion DVIP emulation (normalized coords, linear filter, clamp) ----
#define __KERNEL__ static
#define __CONSTANTREF__ const
#define __TEXTURE2D__ const Img *
#define __TEXTURE2D_WRITE__ Img *
static int g_x, g_y;
#define DEFINE_KERNEL_ITERATORS_XY(a, b) int a = g_x; int b = g_y;
static float px_at(const Img *t, int x, int y, int c) {
    x = x < 0 ? 0 : (x >= t->w ? t->w - 1 : x);
    y = y < 0 ? 0 : (y >= t->h ? t->h - 1 : y);
    return t->rgba[(size_t(y) * t->w + x) * 4 + c];
}
static float4 _tex2DVecN(const Img *t, float u, float v, int) {
    float fx = u * t->w - 0.5f, fy = v * t->h - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - x0, ty = fy - y0;
    float o[4];
    for (int c = 0; c < 4; c++)
        o[c] = px_at(t, x0, y0, c) * (1 - tx) * (1 - ty) + px_at(t, x0 + 1, y0, c) * tx * (1 - ty) +
               px_at(t, x0, y0 + 1, c) * (1 - tx) * ty + px_at(t, x0 + 1, y0 + 1, c) * tx * ty;
    return {o[0], o[1], o[2], o[3]};
}
static void _tex2DVec4Write(Img *t, int x, int y, float4 c) {
    float *p = &t->rgba[(size_t(y) * t->w + x) * 4];
    p[0] = c.x; p[1] = c.y; p[2] = c.z; p[3] = c.w;
}
#include "../build/fuse_kernel.inc"
#else
// ---- Resolve DCTL emulation (integer fetch per channel, row 0 = top) ----
#define __TEXTURE__ const Chan *
struct Chan { const Img *img; int c; };
static float _tex2D(const Chan *t, int x, int y) {
    // Fusion images are stored bottom-up here; DCTL row 0 is the top row.
    int yy = t->img->h - 1 - y;
    return t->img->rgba[(size_t(yy) * t->img->w + x) * 4 + t->c];
}
#define DEFINE_UI_PARAMS(name, label, type, def, ...) static float name = (float)(def);
#include "../dist/Prisma.dctl"
#endif

static bool read_raw(const char *path, Img &img) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    img.rgba.resize(size_t(img.w) * img.h * 4);
    std::vector<float> rgb(size_t(img.w) * img.h * 3);
    size_t n = fread(rgb.data(), sizeof(float), rgb.size(), f);
    fclose(f);
    if (n != rgb.size()) return false;
    // raw files are top-down; store bottom-up (Fusion convention)
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            const float *s = &rgb[(size_t(img.h - 1 - y) * img.w + x) * 3];
            float *d = &img.rgba[(size_t(y) * img.w + x) * 4];
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 1.0f;
        }
    return true;
}

static void write_raw(const char *path, const Img &img) {
    FILE *f = fopen(path, "wb");
    for (int y = img.h - 1; y >= 0; y--)
        for (int x = 0; x < img.w; x++)
            fwrite(&img.rgba[(size_t(y) * img.w + x) * 4], sizeof(float), 3, f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: harness mode in.raw W H out.raw [k=v...]\n"); return 2; }
    g_src.w = g_dst.w = atoi(argv[3]);
    g_src.h = g_dst.h = atoi(argv[4]);
    if (!read_raw(argv[2], g_src)) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    g_dst.rgba.assign(g_src.rgba.size(), 0.0f);

#if defined(TEST_FUSE)
    // Defaults mirror the Fuse defaults (set by run_tests.py via k=v anyway).
    PrismaKParams kp;
    memset(&kp, 0, sizeof kp);
    kp.width = g_src.w;
    kp.height = g_src.h;
    for (int i = 6; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        std::string k = a.substr(0, eq);
        double v = atof(a.c_str() + eq + 1);
        bool found = false;
#define PF(T, name) if (k == #name) { kp.name = (T)v; found = true; }
#include "../build/fields.inc"
#undef PF
        if (!found) { fprintf(stderr, "unknown field %s\n", k.c_str()); return 2; }
    }
    for (g_y = 0; g_y < g_src.h; g_y++)
        for (g_x = 0; g_x < g_src.w; g_x++)
            PrismaKernel(&kp, &g_src, &g_dst);
#else
    for (int i = 6; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        std::string k = "p_" + a.substr(0, eq);
        float v = (float)atof(a.c_str() + eq + 1);
        bool found = false;
#define DV(name) if (k == #name) { name = v; found = true; }
#include "../build/dctl_vars.inc"
#undef DV
        if (!found) { fprintf(stderr, "unknown ui param %s\n", k.c_str()); return 2; }
    }
    Chan r{&g_src, 0}, g{&g_src, 1}, b{&g_src, 2};
    for (int y = 0; y < g_src.h; y++)
        for (int x = 0; x < g_src.w; x++) {
            // DCTL: p_Y = 0 is the top row
            float3 c = transform(g_src.w, g_src.h, x, y, &r, &g, &b);
            float *d = &g_dst.rgba[(size_t(g_src.h - 1 - y) * g_src.w + x) * 4];
            d[0] = c.x; d[1] = c.y; d[2] = c.z; d[3] = 1.0f;
        }
#endif
    write_raw(argv[5], g_dst);
    return 0;
}
