// ============================================================================
//  Prisma — core GPU code (shared by the Fusion Fuse and the Resolve DCTL)
//
//  Scalar-only on purpose: no vector operators, so the same code compiles on
//  CUDA, OpenCL and Metal through both Fusion's DVIP layer and Resolve DCTL.
//
//  The wrapper that includes this file must define, BEFORE it:
//    PRISMA_F3(r,g,b)     -> builds a float3
//    PRISMA_TEXPARAMS     -> texture parameter list   (e.g. "__TEXTURE2D__ src")
//    PRISMA_TEXARGS       -> matching argument list   (e.g. "src")
//    __DEVICE__ float3 prisma_fetch(PRISMA_TEXPARAMS, float x, float y, float W, float H)
//        bilinear fetch at pixel coordinates (x right, y UP, pixel centres on
//        integers), clamped to the frame edge.
// ============================================================================

#define PRISMA_PI  3.14159265358979f
#define PRISMA_TAU 6.28318530717959f

#define PRISMA_MODE_SPLIT  0
#define PRISMA_MODE_FACETS 1
#define PRISMA_MODE_FLUTED 2
#define PRISMA_MODE_GLASS  3

typedef struct
{
    int   mode;
    float cx, cy;          // effect centre, pixels (y up)
    float angle;           // radians, counter-clockwise
    float offset;          // ghost displacement, fraction of frame height
    float softness;        // prism edge softness, fraction of height
    float ghost;           // ghost opacity 0..1 (split / facets)
    float mirror;          // >0.5: split ghost is mirrored across the edge
    int   facets;          // number of facets (facets mode)
    float clearRadius;     // clear centre radius, fraction of height
    float ribWidth;        // fluted rib width, fraction of height
    float glassScale;      // liquid glass frequency (waves per frame height)
    float strength;        // refraction strength (fluted / glass)
    float dispersion;      // chromatic dispersion
    int   samples;         // spectral samples
    float rainbow;         // edge rainbow intensity
    float rainbowWidth;    // edge rainbow width, fraction of height
    float flare;           // lens flare amount
    float threshold;       // flare highlight threshold
    int   ghosts;          // flare ghost count
    float ghostSpacing;    // flare ghost spacing
    float halo;            // flare halo amount
    float haloRadius;      // flare halo radius, fraction of height
    float mixAmount;       // global mix
    float W, H;            // frame size, pixels
} PrismaParams;

// ---------------------------------------------------------------- helpers ---

__DEVICE__ float prisma_clamp01(float x)
{
    return _fminf(_fmaxf(x, 0.0f), 1.0f);
}

__DEVICE__ float prisma_smooth(float e0, float e1, float x)
{
    float t = prisma_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

__DEVICE__ float prisma_bump(float t, float c, float w)
{
    float d = (t - c) / w;
    return _fmaxf(0.0f, 1.0f - d * d);
}

// Approximate visible spectrum: t = 0 red ... t = 1 violet.
__DEVICE__ float3 prisma_spectrum(float t)
{
    float r = prisma_bump(t, 0.10f, 0.34f) + 0.30f * prisma_bump(t, 1.00f, 0.20f);
    float g = prisma_bump(t, 0.47f, 0.30f);
    float b = prisma_bump(t, 0.85f, 0.32f);
    return PRISMA_F3(r, g, b);
}

__DEVICE__ float prisma_luma(float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

// Highlights above the threshold, colour preserved.
__DEVICE__ float3 prisma_bright(float3 c, float thr)
{
    float r = _fmaxf(c.x, 0.0f);
    float g = _fmaxf(c.y, 0.0f);
    float b = _fmaxf(c.z, 0.0f);
    float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float k = _fmaxf(l - thr, 0.0f) / _fmaxf(1.0f - thr, 0.5f);
    float s = k / _fmaxf(l, 0.0001f);
    return PRISMA_F3(r * s, g * s, b * s);
}

// Mirror-fold a pixel coordinate into [0, size-1] so ghosts that look past the
// frame edge show a reflection instead of a smeared edge pixel.
__DEVICE__ float prisma_fold(float x, float size)
{
    float p = 2.0f * size;
    float m = (x + 0.5f) - p * _floor((x + 0.5f) / p);
    if (m > size) m = p - m;
    return m - 0.5f;
}

// ------------------------------------------------------ spectral sampling ---
// Samples the image at (bx, by) + (dx, dy). (bx, by) is achromatic (e.g. a
// reflection); the refractive part (dx, dy) is scaled per wavelength by
// (1 +/- dispersion) and weighted by its spectral colour. Per-channel weights
// are normalised, so with zero dispersion the result is exactly the displaced
// image (white stays white).
__DEVICE__ float3 prisma_dispersed(PRISMA_TEXPARAMS, float bx, float by, float dx, float dy, PrismaParams P)
{
    int n = P.samples;
    if (n < 1) n = 1;
    if (n == 1 || P.dispersion == 0.0f)
        return prisma_fetch(PRISMA_TEXARGS, prisma_fold(bx + dx, P.W), prisma_fold(by + dy, P.H), P.W, P.H);

    float ar = 0.0f, ag = 0.0f, ab = 0.0f;
    float wr = 0.0f, wg = 0.0f, wb = 0.0f;
    for (int i = 0; i < n; i++)
    {
        float t = ((float)i + 0.5f) / (float)n;
        float s = 1.0f + P.dispersion * (t - 0.5f);
        float3 w = prisma_spectrum(t);
        float3 c = prisma_fetch(PRISMA_TEXARGS, prisma_fold(bx + dx * s, P.W), prisma_fold(by + dy * s, P.H), P.W, P.H);
        ar += c.x * w.x;  wr += w.x;
        ag += c.y * w.y;  wg += w.y;
        ab += c.z * w.z;  wb += w.z;
    }
    return PRISMA_F3(ar / _fmaxf(wr, 0.000001f),
                     ag / _fmaxf(wg, 0.000001f),
                     ab / _fmaxf(wb, 0.000001f));
}

// Rainbow fringe along an edge; sd = signed distance to the edge in pixels.
__DEVICE__ float3 prisma_edge(float sd, float widthPx, float intensity, float lum)
{
    float x = sd / _fmaxf(widthPx, 0.5f);
    float g = _expf(-x * x);
    float3 s = prisma_spectrum(prisma_clamp01(0.5f + 0.35f * x));
    float k = intensity * g * (0.25f + _fminf(_fmaxf(lum, 0.0f), 2.0f));
    return PRISMA_F3(s.x * k, s.y * k, s.z * k);
}

// --------------------------------------------------------------- lens flare -
// Image-driven flare: highlights are mirrored through the optical centre into
// a chain of tinted ghosts, plus a chromatic halo ring.
__DEVICE__ float3 prisma_flare(PRISMA_TEXPARAMS, float px, float py, PrismaParams P)
{
    float ox = 0.5f * P.W, oy = 0.5f * P.H;
    float gvx = (ox - px) * P.ghostSpacing;
    float gvy = (oy - py) * P.ghostSpacing;
    float maxLen = _sqrtf(ox * ox + oy * oy);

    float ar = 0.0f, ag = 0.0f, ab = 0.0f;

    int G = P.ghosts;
    for (int j = 0; j < G; j++)
    {
        float sx = px + gvx * (float)(j + 1);
        float sy = py + gvy * (float)(j + 1);
        if (sx < 0.0f || sy < 0.0f || sx > P.W - 1.0f || sy > P.H - 1.0f) continue;
        float ddx = sx - ox, ddy = sy - oy;
        float fall = _fmaxf(1.0f - _sqrtf(ddx * ddx + ddy * ddy) / maxLen, 0.0f);
        // a ghost magnified by 1/scale spreads its light over 1/scale^2 the area
        float scale = 1.0f - P.ghostSpacing * (float)(j + 1);
        float w = fall * fall * scale * scale;
        if (w <= 0.0f) continue;

        // five taps (centre + diagonals) soften the ghost; bigger ghosts are softer
        float rad = 0.0015f * P.H * (float)(j + 1);
        float3 c0 = prisma_bright(prisma_fetch(PRISMA_TEXARGS, sx + rad, sy + rad, P.W, P.H), P.threshold);
        float3 c1 = prisma_bright(prisma_fetch(PRISMA_TEXARGS, sx - rad, sy + rad, P.W, P.H), P.threshold);
        float3 c2 = prisma_bright(prisma_fetch(PRISMA_TEXARGS, sx + rad, sy - rad, P.W, P.H), P.threshold);
        float3 c3 = prisma_bright(prisma_fetch(PRISMA_TEXARGS, sx - rad, sy - rad, P.W, P.H), P.threshold);
        float3 c4 = prisma_bright(prisma_fetch(PRISMA_TEXARGS, sx, sy, P.W, P.H), P.threshold);

        float t = (G > 1) ? (float)j / (float)(G - 1) : 0.5f;
        float3 tint = prisma_spectrum(0.15f + 0.7f * t);
        float k = 0.2f * w;
        ar += (c0.x + c1.x + c2.x + c3.x + c4.x) * k * (0.35f + 0.9f * tint.x);
        ag += (c0.y + c1.y + c2.y + c3.y + c4.y) * k * (0.35f + 0.9f * tint.y);
        ab += (c0.z + c1.z + c2.z + c3.z + c4.z) * k * (0.35f + 0.9f * tint.z);
    }

    if (P.halo > 0.0f)
    {
        float hl = _sqrtf(gvx * gvx + gvy * gvy);
        if (hl > 0.001f)
        {
            float hx = gvx / hl, hy = gvy / hl;
            float hr = P.haloRadius * P.H;
            float spread = 0.012f * (1.0f + P.dispersion);
            float cx = px + hx * hr, cy = py + hy * hr;
            float ddx = cx - ox, ddy = cy - oy;
            float fall = _fmaxf(1.0f - _sqrtf(ddx * ddx + ddy * ddy) / (0.6f * maxLen), 0.0f);
            float w = P.halo * fall * fall * fall * fall * fall;
            if (w > 0.0f)
            {
                float3 hrC = prisma_bright(prisma_fetch(PRISMA_TEXARGS, px + hx * hr * (1.0f + spread), py + hy * hr * (1.0f + spread), P.W, P.H), P.threshold);
                float3 hgC = prisma_bright(prisma_fetch(PRISMA_TEXARGS, cx, cy, P.W, P.H), P.threshold);
                float3 hbC = prisma_bright(prisma_fetch(PRISMA_TEXARGS, px + hx * hr * (1.0f - spread), py + hy * hr * (1.0f - spread), P.W, P.H), P.threshold);
                ar += hrC.x * w;
                ag += hgC.y * w;
                ab += hbC.z * w;
            }
        }
    }

    return PRISMA_F3(ar * P.flare, ag * P.flare, ab * P.flare);
}

// ------------------------------------------------------------- main entry ---
__DEVICE__ float3 prisma_process(PRISMA_TEXPARAMS, float px, float py, PrismaParams P)
{
    float H = P.H;
    float3 orig = prisma_fetch(PRISMA_TEXARGS, px, py, P.W, H);

    float rx = px - P.cx;
    float ry = py - P.cy;
    float ca = _cosf(P.angle);
    float sa = _sinf(P.angle);
    float soft = _fmaxf(P.softness * H, 0.5f);
    float rbw = P.rainbowWidth * H;

    float bx = px, by = py;       // achromatic ghost source (reflection)
    float dx = 0.0f, dy = 0.0f;   // dispersive displacement (refraction)
    float mask = 1.0f;            // where the ghost is visible
    float opacity = 1.0f;
    float edgeA = 1000000.0f;     // signed distances for rainbow fringes
    float edgeAWeight = 0.0f;
    float edgeB = 1000000.0f;
    float edgeBWeight = 0.0f;

    if (P.mode == PRISMA_MODE_SPLIT)
    {
        // A prism edge through the centre; beyond it a displaced copy.
        float d = rx * ca + ry * sa;
        mask = prisma_smooth(-soft, soft, d);
        opacity = P.ghost;
        if (P.mirror > 0.5f) { bx = px - 2.0f * d * ca; by = py - 2.0f * d * sa; }
        dx = -ca * P.offset * H;
        dy = -sa * P.offset * H;
        edgeA = d;
        edgeAWeight = 1.0f;
    }
    else if (P.mode == PRISMA_MODE_FACETS)
    {
        // Multi-faceted prism: N wedges around a clear centre, each one shows
        // a copy pushed outward along its own axis.
        int n = P.facets;
        if (n < 2) n = 2;
        float seg = PRISMA_TAU / (float)n;
        float r = _sqrtf(rx * rx + ry * ry);
        float th = _atan2f(ry, rx) - P.angle;
        th = th - PRISMA_TAU * _floor(th / PRISMA_TAU);
        float k = _floor(th / seg);
        float local = th - (k + 0.5f) * seg;
        float phi = P.angle + (k + 0.5f) * seg;
        dx = -_cosf(phi) * P.offset * H;
        dy = -_sinf(phi) * P.offset * H;
        float clearR = P.clearRadius * H;
        mask = prisma_smooth(clearR - soft, clearR + soft, r);
        opacity = P.ghost;
        float dist = r * _sinf(_fmaxf(0.5f * seg - _fabs(local), 0.0f));
        edgeA = (local > 0.0f) ? -dist : dist;
        edgeAWeight = mask;
        edgeB = r - clearR;
        edgeBWeight = (P.clearRadius > 0.0f) ? 1.0f : 0.0f;
    }
    else if (P.mode == PRISMA_MODE_FLUTED)
    {
        // Fluted / ribbed glass: every rib is a small cylindrical lens.
        float ribPx = _fmaxf(P.ribWidth * H, 2.0f);
        float u = (rx * ca + ry * sa) / ribPx;
        float fr = u - _floor(u) - 0.5f;
        float amt = -2.0f * fr * ribPx * P.strength;
        dx = ca * amt;
        dy = sa * amt;
        float dist = (0.5f - _fabs(fr)) * ribPx;
        edgeA = (fr > 0.0f) ? -dist : dist;
        edgeAWeight = 0.5f;
    }
    else
    {
        // Liquid glass: smooth, organic refraction field.
        float f = P.glassScale * PRISMA_TAU / H;
        float gx = (rx * ca + ry * sa) * f;
        float gy = (-rx * sa + ry * ca) * f;
        float n1 = _sinf(gy + 1.7f * _sinf(gx * 0.63f + 0.4f)) + 0.5f * _sinf(gx * 2.1f - gy * 1.3f + 1.1f);
        float n2 = _sinf(gx + 1.7f * _sinf(gy * 0.71f + 2.3f)) + 0.5f * _sinf(gy * 2.3f + gx * 1.1f + 0.3f);
        float amt = P.strength * 0.03f * H;
        float lx = n1 * amt, ly = n2 * amt;
        dx = lx * ca - ly * sa;
        dy = lx * sa + ly * ca;
    }

    float3 g = prisma_dispersed(PRISMA_TEXARGS, bx, by, dx, dy, P);
    float m = mask * opacity;
    float er = orig.x + (g.x - orig.x) * m;
    float eg = orig.y + (g.y - orig.y) * m;
    float eb = orig.z + (g.z - orig.z) * m;

    if (P.rainbow > 0.0f)
    {
        float lum = prisma_luma(g);
        if (edgeAWeight > 0.0f)
        {
            float3 e = prisma_edge(edgeA, rbw, P.rainbow * edgeAWeight, lum);
            er += e.x; eg += e.y; eb += e.z;
        }
        if (edgeBWeight > 0.0f)
        {
            float3 e = prisma_edge(edgeB, rbw, P.rainbow * edgeBWeight, lum);
            er += e.x; eg += e.y; eb += e.z;
        }
    }

    if (P.flare > 0.0f)
    {
        float3 fl = prisma_flare(PRISMA_TEXARGS, px, py, P);
        er += fl.x; eg += fl.y; eb += fl.z;
    }

    float mx = prisma_clamp01(P.mixAmount);
    return PRISMA_F3(orig.x + (er - orig.x) * mx,
                     orig.y + (eg - orig.y) * mx,
                     orig.z + (eb - orig.z) * mx);
}
