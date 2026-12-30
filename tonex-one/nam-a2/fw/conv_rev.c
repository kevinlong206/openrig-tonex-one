/* IR Reverb: non-uniform partitioned convolution (conv_rev.h), run at 48 kHz / CR_D: the mono input is
 * decimated and the stereo wet output interpolated back (63-tap linear-phase FIR), which cuts the
 * convolution work by about CR_D. CR_D 2 (24 kHz): flat to 9.3 kHz, -6 dB at 10.5 kHz; the wet path is
 * 94 samples (2 ms) late: 62 for the two filters, 32 because the decimated IR starts 16 samples late to
 * keep the band-limited IR's pre-ringing. CR_D 3 (16 kHz): flat to 5.5 kHz, -6 dB at 7 kHz, 95 samples.
 * Code runs from SDRAM (COLD_TEXT) and every buffer lives in SDRAM, where a cache-line miss costs ~100
 * CPU cycles, so the layout is built around memory traffic rather than arithmetic:
 *   - forward FFTs of the real input run at half size (two-for-one split, cr_post);
 *   - the bit-reversed load is fused into the FFT: the first CR_CHUNK_LG stages run chunk by chunk
 *     in cache, the remaining stages as full passes fused in pairs (radix 2^2);
 *   - twiddles are stored per stage, contiguous (tws[2^s - 1 + pos] = exp(-i pi pos / 2^s));
 *   - spectra (IR and input) are fp16, accumulators stay in cache across partitions per bin chunk;
 *   - the forward FFT's result goes straight into the input-spectrum ring (no copy). */
#include "conv_rev.h"
#include "dsp_math.h"
#include "sdram.h"
#include <string.h>

#if defined(__arm__)
#include "board.h"
#define CR_CYC() board_cycles()
#else
#define CR_CYC() 0u
#endif

typedef __fp16 cr_h;

#ifndef CR_D
#define CR_D   2u                          /* decimation: 2 (24 kHz engine) or 3 (16 kHz) */
#endif
#define CR_B   (DSP_BLOCK_SIZE / CR_D)     /* engine block, in engine samples */
#define CR_T   63u                         /* resampling FIR taps */
#define CR_DH  128u                        /* 48 kHz input history (>= CR_T + DSP_BLOCK_SIZE) */
#define CR_UH  64u                         /* engine-rate wet history (>= CR_T / CR_D + CR_B) */
#define CR_IRQ ((CR_T / 2u + CR_D - 1u) / CR_D) /* IR delay, engine samples: CR_D * CR_IRQ >= CR_T / 2 */
#define CR_MAXI ((CONV_REV_MAX_SAMPLES + CR_T / 2u + CR_D * CR_IRQ + CR_D - 1u) / CR_D) /* IR, engine samples */
/* In-place IR decimation: outputs from CR_HEAD on only overwrite inputs no later output reads. */
#define CR_HEAD ((CR_T - 1u - CR_T / 2u + CR_D * CR_IRQ - CR_D) / (CR_D - 1u) + 1u)
typedef char cr_blk_check[((CR_D == 2 || CR_D == 3) && DSP_BLOCK_SIZE % CR_D == 0 && CR_DH >= CR_T + DSP_BLOCK_SIZE && CR_D * CR_IRQ >= CR_T / 2u &&
                           CR_UH >= CR_T / CR_D + 1u + CR_B) ? 1 : -1];

/* Kaiser (beta 5) windowed sinc at 48 kHz, unity DC gain: 10.5 kHz for CR_D 2, 7 kHz for CR_D 3.
 * The ToneX One has less room in its boot image; its table travels with the cold engine. */
#ifndef TONEX_PEDAL_IK129
COLD_RODATA
#endif
static const float k_cr_fir[CR_T] = {
#if CR_D == 2
    -3.698015592e-04f, -2.143816936e-04f,  6.523434603e-04f,  7.462074586e-04f,
    -7.655362713e-04f, -1.624549785e-03f,  4.298048730e-04f,  2.718985842e-03f,
     6.464548670e-04f, -3.691249473e-03f, -2.652090490e-03f,  4.001530186e-03f,
     5.540730996e-03f, -2.985813980e-03f, -8.917105225e-03f,  9.046792492e-18f,
     1.197805861e-02f,  5.397150402e-03f, -1.352674150e-02f, -1.326896776e-02f,
     1.204010895e-02f,  2.318704424e-02f, -5.696916742e-03f, -3.422227837e-02f,
    -7.908243232e-03f,  4.505968359e-02f,  3.336971212e-02f, -5.422232629e-02f,
    -8.641398005e-02f,  6.035735270e-02f,  3.115486833e-01f,  4.376122617e-01f,
     3.115486833e-01f,  6.035735270e-02f, -8.641398005e-02f, -5.422232629e-02f,
     3.336971212e-02f,  4.505968359e-02f, -7.908243232e-03f, -3.422227837e-02f,
    -5.696916742e-03f,  2.318704424e-02f,  1.204010895e-02f, -1.326896776e-02f,
    -1.352674150e-02f,  5.397150402e-03f,  1.197805861e-02f,  9.046792492e-18f,
    -8.917105225e-03f, -2.985813980e-03f,  5.540730996e-03f,  4.001530186e-03f,
    -2.652090490e-03f, -3.691249473e-03f,  6.464548670e-04f,  2.718985842e-03f,
     4.298048730e-04f, -1.624549785e-03f, -7.655362713e-04f,  7.462074586e-04f,
     6.523434603e-04f, -2.143816936e-04f, -3.698015592e-04f
#else
    -4.916889814e-05f,  3.957592258e-04f,  7.771350667e-04f,  5.271601786e-04f,
    -5.268226920e-04f, -1.696912567e-03f, -1.746225286e-03f,  2.328701627e-18f,
     2.626437963e-03f,  3.855669844e-03f,  1.825101571e-03f, -2.826891294e-03f,
    -6.600658417e-03f, -5.511960509e-03f,  1.185620308e-03f,  9.130916632e-03f,
     1.127264549e-02f,  3.646860066e-03f, -9.894456542e-03f, -1.874779281e-02f,
    -1.318064263e-02f,  6.489694962e-03f,  2.695364484e-02f,  2.960994222e-02f,
     5.286155935e-03f, -3.445528152e-02f, -5.949494485e-02f, -3.830550189e-02f,
     3.973519017e-02f,  1.522061881e-01f,  2.517773418e-01f,  2.914715912e-01f,
     2.517773418e-01f,  1.522061881e-01f,  3.973519017e-02f, -3.830550189e-02f,
    -5.949494485e-02f, -3.445528152e-02f,  5.286155935e-03f,  2.960994222e-02f,
     2.695364484e-02f,  6.489694962e-03f, -1.318064263e-02f, -1.874779281e-02f,
    -9.894456542e-03f,  3.646860066e-03f,  1.127264549e-02f,  9.130916632e-03f,
     1.185620308e-03f, -5.511960509e-03f, -6.600658417e-03f, -2.826891294e-03f,
     1.825101571e-03f,  3.855669844e-03f,  2.626437963e-03f,  2.328701627e-18f,
    -1.746225286e-03f, -1.696912567e-03f, -5.268226920e-04f,  5.271601786e-04f,
     7.771350667e-04f,  3.957592258e-04f, -4.916889814e-05f
#endif
};

/* At 12 frames only the first partition shrinks; keep the tail partitions as long as at 24
 * frames so the full IR still fits. Level l > 0 starts at twice its partition length. */
#define CR_LEVELS 5u
#define CR_LVL_SHIFT(l) (2u * (l) + (DSP_BLOCK_SIZE == 12 && (l) != 0u))
#if (DSP_BLOCK_SIZE == 12 || DSP_BLOCK_SIZE == 24) && CR_D == 3
#define CR_NMAX_LOG2 12u   /* last level: P = 2048, N = 4096 */
#define CR_RING      16384u
#elif DSP_BLOCK_SIZE == 48 && CR_D == 2
#define CR_NMAX_LOG2 14u   /* last level: P = 6144, N = 16384 */
#define CR_RING      32768u
#else
#define CR_NMAX_LOG2 13u   /* last level: P = 3072 or 4096, N = 8192 */
#define CR_RING      16384u
#endif
#define CR_NMAX      (1u << CR_NMAX_LOG2)
#define CR_MASK      (CR_RING - 1u)
#define CR_PD_MAX    (12000u / CR_D) /* 250 ms */
#define CR_FORCE     0xFFFFFFFFu
#define CR_CHUNK_LG  10u    /* FFT stages run per 1024-point (8 KB) chunk while it sits in cache */
#define CR_SLICE     256u   /* work units between cycle-budget checks */
#define CR_PARTS_MAX 32u
#define CR_BUILD_OPS 1024u  /* work units per background slice (an IR switch must not stall audio) */
#define CR_CLEAR_N   1024u  /* ring floats cleared per block while resyncing (x3 buffers: 12 KB of SDRAM) */
#define CR_F16_MAX   65000.0f
#define CR_BG_FIRST  2u      /* levels from here run in the main loop's idle time (conv_rev_bg_step) */
#define CR_BG_CYC    25000u  /* cycles per background slice (~40 us: the codec holds 1 ms) */
#define CR_ASSIST_CYC 30000u /* cycles per audio block helping a background job near its deadline */
#define CR_BG_PACE_MAX 20000u /* per-block cap on a background level's catch-up work */

#define CR_PMAX ((uint32_t)CR_B << CR_LVL_SHIFT(CR_LEVELS - 1u))
/* Levels below CR_FIRST are skipped: the wet path starts CR_WET_DELAY engine samples late (as a
 * minimum pre-delay) instead of running the small per-block partitions that make it zero-latency. */
#ifndef CR_FIRST
#define CR_FIRST 0u
#endif
#define CR_WET_DELAY ((CR_FIRST) ? 2u * ((uint32_t)CR_B << CR_LVL_SHIFT(CR_FIRST)) : 0u)
typedef char cr_first_check[(CR_FIRST <= CR_BG_FIRST) ? 1 : -1];
/* Ring lengths must cover a last-level segment, its pre-delay and three partitions of output. */
typedef char cr_ring_check[(CR_RING >= 2u * CR_PMAX + CR_PD_MAX && CR_RING >= 4u * CR_PMAX &&
                            CR_NMAX >= 2u * CR_PMAX && CR_NMAX < 4u * CR_PMAX) ? 1 : -1];

/* Work-unit weights (roughly cycles / 10 with SDRAM misses): the job quota spreads these evenly. */
#define CR_W_FILL  2u  /* one bit-reversed (gathered) input element */
#define CR_W_BF    1u  /* one butterfly inside a cached chunk */
#define CR_W_R4    3u  /* one radix-2^2 group inside a cached chunk (4 butterflies) */
#define CR_W_BF2   6u  /* one fused radix-2^2 group in a full pass (4 butterflies) */
#define CR_W_BF1   2u  /* one butterfly in a single full pass */
#define CR_W_POST  3u  /* one real-split bin pair */
#define CR_W_MAC   2u  /* one bin of one partition */
#define CR_W_OLA   1u  /* one output sample */

enum { JP_IDLE = 0, JP_FWD, JP_POST, JP_CMAC, JP_INV, JP_OLA };
enum { CR_FILL_REAL = 0, CR_FILL_ACC = 1 };

typedef struct { uint32_t stage, chunk, pos; } cr_fft_t;

typedef struct {
    uint8_t      mode;            /* CR_FILL_* */
    const float *src;             /* REAL: samples x[j] = src[(start + j) & mask] for j < lim, else 0 */
    uint32_t     start, mask, lim;
} cr_fill_t;

typedef struct {
    uint32_t P, N, lg, bins, S;  /* partition, FFT size, log2 N, N/2+1, output offset */
    uint32_t So;                 /* IR offset: S less the wet delay */
    uint32_t parts_max, parts;   /* allocated / used by the loaded IR */
    uint32_t xs_h, hs_h;         /* X slot / H partition strides in fp16 values (cr_stride) */
    cr_h    *H;                  /* [parts][bins][4]: IR spectra, L re, L im, R re, R im */
    cr_h    *X;                  /* [parts][bins][2]: input spectra (delay line) */
    float   *w;                  /* [N] complex work buffer */
    float   *acc;                /* [bins][4] accumulators, as H */
    uint32_t head, filled;       /* newest X slot; segments stored since the last resync */
    uint32_t cnt;                /* samples into the current segment */
    uint32_t quota;              /* work units per block */
    uint32_t t0, pd;             /* the running job's segment end and pre-delay */
    cr_fft_t f;
    uint32_t pos;
    uint32_t job_cyc, cyc_budget; /* cycles spent on this job; per-block budget from the last job */
    uint32_t est;                /* background levels: the last job's total cycles (grown after a drop) */
    uint8_t  phase;              /* JP_* */
} cr_lvl_t;

typedef struct {
    cr_lvl_t L[CR_LEVELS];
    float   *tws;                /* [NMAX - 1] complex, per stage (see top) */
    float   *in_ring;            /* mono input */
    float   *out_l, *out_r;      /* overlap-add output */
    float   *stage;              /* [2][MAX] upload staging (shares the last level's X) */
#ifdef TONEX_PEDAL_IK129
    /* Keep decimated impulses, not ten sets of FFT buffers. */
    cr_h (*bank)[2][CR_MAXI];
    struct { uint32_t len; uint8_t channels; char label[9]; } favorite[CONV_REV_FAVORITES];
    uint8_t count, selected, saving, recalling;
#endif
    uint32_t t;                  /* samples processed since the last resync */
    uint32_t blk, last_run_blk, owner_blk;
    int8_t   owner;
    uint8_t  state, channels, run;  /* run: 0 resync needed, 1 clearing, 2 running */
    uint32_t clear_pos;
    uint32_t len, received;      /* 48 kHz samples */
    uint32_t leni;               /* IR samples at the engine rate */
    uint32_t n48;                /* 48 kHz samples since the last resync */
    float    dh[CR_DH];          /* decimator input history (mono, 48 kHz) */
    float    uh_l[CR_UH], uh_r[CR_UH]; /* interpolator input history (wet, engine rate, x CR_D) */
    uint8_t  b_dec, b_dch;       /* IR decimation (before the spectra): running, channel */
    uint32_t b_di;
    float    b_head[CR_HEAD];         /* the first outputs, written last (in-place decimation) */
    float    lp_l, lp_r;
    uint8_t  b_lvl, b_ch, b_phase;
    uint32_t b_part, b_pos;
    cr_fft_t b_f;
    size_t   bytes;
    /* Cycle stats per level + whole block (index CR_LEVELS), published every 1024 processed blocks. */
    uint32_t st_sum[CR_LEVELS + 1u], st_max[CR_LEVELS + 1u], st_n;
    uint32_t st_avg_pub[CR_LEVELS + 1u], st_max_pub[CR_LEVELS + 1u];
    uint32_t late, assist, bg_max, bg_max_pub;
} cr_t;

static cr_t *g_cr;

static inline uint32_t cr_rev(uint32_t i, uint32_t lg) {
#if defined(__arm__)
    uint32_t r;
    __asm__("rbit %0, %1" : "=r"(r) : "r"(i));
    return r >> (32u - lg);
#else
    uint32_t r = 0u;
    for (uint32_t b = 0u; b < lg; b++) { r = (r << 1) | (i & 1u); i >>= 1; }
    return r;
#endif
}

#define CR_PF(p) __builtin_prefetch(p)
#define CR_PF_AHEAD 8u /* elements ahead for gathers */

static inline uint32_t cr_min(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
static inline uint32_t cr_max1(uint32_t a) { return a ? a : 1u; }
static inline uint32_t cr_sub(uint32_t a, uint32_t b) { return (a > b) ? a - b : 0u; }
static inline cr_h cr_f16(float v) {
    return (cr_h)((v > CR_F16_MAX) ? CR_F16_MAX : (v < -CR_F16_MAX) ? -CR_F16_MAX : v);
}

/* Two fp16 values packed in a word (low half first) to floats: one load, two conversions. */
static inline void cr_h2f(uint32_t v, float *lo, float *hi) {
#if defined(__arm__)
    float a, b;
    __asm__("vmov %0, %2\n\tvcvtt.f32.f16 %1, %0\n\tvcvtb.f32.f16 %0, %0" : "=&t"(a), "=&t"(b) : "r"(v));
    *lo = a;
    *hi = b;
#else
    union { uint32_t u; cr_h h[2]; } c;
    c.u = v;
    *lo = (float)c.h[0];
    *hi = (float)c.h[1];
#endif
}

/* Bit test: -ffast-math lets the compiler assume floats are finite. */
static inline int cr_finite(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return (v.u & 0x7F800000u) != 0x7F800000u;
}

/* cos / sin of 2 pi k / NMAX for k < NMAX/2, by octant symmetry (|error| < 1e-7). */
COLD_TEXT static void cr_sincos(uint32_t k, float *c, float *s) {
    const uint32_t q4 = CR_NMAX / 4u, q8 = CR_NMAX / 8u;
    uint32_t quad = k / q4, r = k % q4;
    uint32_t m = (r <= q8) ? r : q4 - r;
    float x = (float)m * (6.283185307179586f / (float)CR_NMAX);
    float x2 = x * x;
    float sx = x * (1.0f - x2 * (1.0f / 6.0f) * (1.0f - x2 * (1.0f / 20.0f) * (1.0f - x2 * (1.0f / 42.0f) * (1.0f - x2 * (1.0f / 72.0f)))));
    float cx = 1.0f - x2 * 0.5f * (1.0f - x2 * (1.0f / 12.0f) * (1.0f - x2 * (1.0f / 30.0f) * (1.0f - x2 * (1.0f / 56.0f))));
    float ca = (r <= q8) ? cx : sx;
    float sa = (r <= q8) ? sx : cx;
    if (quad) { float t = ca; ca = -sa; sa = t; }
    *c = ca;
    *s = sa;
}

/* Radix-2 DIT butterflies [j0, j1) of stage s. */
COLD_TEXT static void cr_bfly(const float *tws, float *w, uint32_t s, uint32_t j0, uint32_t j1, float sg) {
    const uint32_t h = 1u << s;
    const float *tw = tws + 2u * (h - 1u);
    for (uint32_t j = j0; j < j1; j++) {
        uint32_t p = j & (h - 1u);
        uint32_t i0 = ((j >> s) << (s + 1u)) + p;
        float *a = &w[2u * i0], *b = &w[2u * (i0 + h)];
        if (s >= CR_CHUNK_LG && (p & 3u) == 0u) { CR_PF(a + 16); CR_PF(b + 16); }
        float wr = tw[2u * p], wi = sg * tw[2u * p + 1u];
        float tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
        float ar = a[0], ai = a[1];
        b[0] = ar - tr;
        b[1] = ai - ti;
        a[0] = ar + tr;
        a[1] = ai + ti;
    }
}

/* Stages s and s + 1 in one pass: groups [q0, q1) of 4 points (a, b, c, d) h = 2^s apart. */
COLD_TEXT static void cr_bfly2(const float *tws, float *w, uint32_t s, uint32_t q0, uint32_t q1, float sg) {
    const uint32_t h = 1u << s;
    const float *ta = tws + 2u * (h - 1u), *tb = tws + 2u * (2u * h - 1u);
    for (uint32_t q = q0; q < q1; q++) {
        uint32_t p = q & (h - 1u);
        uint32_t i0 = ((q >> s) << (s + 2u)) + p;
        float *a = &w[2u * i0], *b = a + 2u * h, *c = b + 2u * h, *d = c + 2u * h;
        if ((p & 3u) == 0u) { CR_PF(a + 16); CR_PF(b + 16); CR_PF(c + 16); CR_PF(d + 16); }
        float w1r = ta[2u * p], w1i = sg * ta[2u * p + 1u];
        float tr = b[0] * w1r - b[1] * w1i, ti = b[0] * w1i + b[1] * w1r;
        float ar = a[0] + tr, ai = a[1] + ti, br = a[0] - tr, bi = a[1] - ti;
        tr = d[0] * w1r - d[1] * w1i;
        ti = d[0] * w1i + d[1] * w1r;
        float cr = c[0] + tr, ci = c[1] + ti, dr = c[0] - tr, di = c[1] - ti;
        float w2r = tb[2u * p], w2i = sg * tb[2u * p + 1u];
        tr = cr * w2r - ci * w2i;
        ti = cr * w2i + ci * w2r;
        a[0] = ar + tr; a[1] = ai + ti; c[0] = ar - tr; c[1] = ai - ti;
        float w3r = tb[2u * (p + h)], w3i = sg * tb[2u * (p + h) + 1u];
        tr = dr * w3r - di * w3i;
        ti = dr * w3i + di * w3r;
        b[0] = br + tr; b[1] = bi + ti; d[0] = br - tr; d[1] = bi - ti;
    }
}

/* Stages s and s + 1 over one cached chunk of csz points, twiddles hoisted per position p. */
COLD_TEXT static void cr_r4_chunk(const float *tws, float *w, uint32_t s, uint32_t csz, float sg) {
    const uint32_t h = 1u << s, ng = csz / (4u * h);
    const float *ta = tws + 2u * (h - 1u), *tb = tws + 2u * (2u * h - 1u);
    for (uint32_t p = 0u; p < h; p++) {
        const float w1r = ta[2u * p], w1i = sg * ta[2u * p + 1u];
        const float w2r = tb[2u * p], w2i = sg * tb[2u * p + 1u];
        const float w3r = tb[2u * (p + h)], w3i = sg * tb[2u * (p + h) + 1u];
        float *a = &w[2u * p];
        for (uint32_t q = 0u; q < ng; q++, a += 8u * h) {
            float *b = a + 2u * h, *c = b + 2u * h, *d = c + 2u * h;
            float br0 = b[0], bi0 = b[1], dr0 = d[0], di0 = d[1];
            float tr = br0 * w1r - bi0 * w1i, ti = br0 * w1i + bi0 * w1r;
            float ar = a[0] + tr, ai = a[1] + ti, br = a[0] - tr, bi = a[1] - ti;
            tr = dr0 * w1r - di0 * w1i;
            ti = dr0 * w1i + di0 * w1r;
            float cr = c[0] + tr, ci = c[1] + ti, dr = c[0] - tr, di = c[1] - ti;
            tr = cr * w2r - ci * w2i;
            ti = cr * w2i + ci * w2r;
            a[0] = ar + tr; a[1] = ai + ti; c[0] = ar - tr; c[1] = ai - ti;
            tr = dr * w3r - di * w3i;
            ti = dr * w3i + di * w3r;
            b[0] = br + tr; b[1] = bi + ti; d[0] = br - tr; d[1] = bi - ti;
        }
    }
}

/* Writes w[i0..i1) (complex) in bit-reversed order from the job's source. */
COLD_TEXT static void cr_fill(const cr_fill_t *fl, const float *acc, float *w, uint32_t lg, uint32_t i0, uint32_t i1) {
    if (fl->mode == CR_FILL_REAL) { /* z[n] = x[2n] + j x[2n+1] */
        const float *src = fl->src;
        for (uint32_t i = i0; i < i1; i++) {
            CR_PF(&src[(fl->start + 2u * cr_rev(i + CR_PF_AHEAD, lg)) & fl->mask]);
            uint32_t j = 2u * cr_rev(i, lg);
            w[2u * i] = (j < fl->lim) ? src[(fl->start + j) & fl->mask] : 0.0f;
            w[2u * i + 1u] = (j + 1u < fl->lim) ? src[(fl->start + j + 1u) & fl->mask] : 0.0f;
        }
    } else { /* Z = A_L + j A_R over all N bins: one inverse FFT gives L (real) and R (imaginary) */
        const uint32_t n = 1u << lg;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t kp = cr_rev((i + CR_PF_AHEAD) & (n - 1u), lg);
            CR_PF(&acc[4u * ((kp <= n / 2u) ? kp : n - kp)]);
            uint32_t k = cr_rev(i, lg);
            if (k <= n / 2u) {
                const float *a = &acc[4u * k];
                w[2u * i] = a[0] - a[3];
                w[2u * i + 1u] = a[1] + a[2];
            } else {
                const float *a = &acc[4u * (n - k)];
                w[2u * i] = a[0] + a[3];
                w[2u * i + 1u] = a[2] - a[1];
            }
        }
    }
}

/* In-place FFT of 2^lg points, input filled from fl: the first CR_CHUNK_LG stages chunk by chunk
 * (fill + stages while the chunk is cached), then full passes fused in pairs. Returns 1 when done. */
COLD_TEXT static int cr_fft_job(const float *tws, const float *acc, float *w, uint32_t lg, int inv,
                                const cr_fill_t *fl, cr_fft_t *f, uint32_t *left) {
    const uint32_t C = cr_min(CR_CHUNK_LG, lg), csz = 1u << C, nch = 1u << (lg - C);
    const float sg = inv ? -1.0f : 1.0f;
    while (f->chunk < nch) {
        if (*left == 0u) return 0;
        const uint32_t base = f->chunk << C;
        if (f->stage == 0u) {
            uint32_t n = cr_min(csz - f->pos, cr_max1(*left / CR_W_FILL));
            cr_fill(fl, acc, w, lg, base + f->pos, base + f->pos + n);
            f->pos += n;
            *left = cr_sub(*left, n * CR_W_FILL);
            if (f->pos == csz) { f->pos = 0u; f->stage = 1u; }
        } else { /* whole-chunk passes: stage pairs as radix 2^2, an odd last stage as radix 2 */
            const uint32_t s = f->stage - 1u;
            if (s + 1u < C) {
                cr_r4_chunk(tws, &w[2u * base], s, csz, sg);
                f->stage += 2u;
                *left = cr_sub(*left, (csz / 4u) * CR_W_R4);
            } else {
                cr_bfly(tws, &w[2u * base], s, 0u, csz / 2u, sg);
                f->stage += 1u;
                *left = cr_sub(*left, (csz / 2u) * CR_W_BF);
            }
            if (f->stage > C) { f->stage = 0u; f->chunk++; }
        }
    }
    for (;;) {
        const uint32_t s = C + f->stage;
        if (s >= lg) return 1;
        if (*left == 0u) return 0;
        if (s + 1u < lg) {
            const uint32_t ng = 1u << (lg - 2u);
            uint32_t n = cr_min(ng - f->pos, cr_max1(*left / CR_W_BF2));
            cr_bfly2(tws, w, s, f->pos, f->pos + n, sg);
            f->pos += n;
            *left = cr_sub(*left, n * CR_W_BF2);
            if (f->pos == ng) { f->pos = 0u; f->stage += 2u; }
        } else {
            const uint32_t nb = 1u << (lg - 1u);
            uint32_t n = cr_min(nb - f->pos, cr_max1(*left / CR_W_BF1));
            cr_bfly(tws, w, s, f->pos, f->pos + n, sg);
            f->pos += n;
            *left = cr_sub(*left, n * CR_W_BF1);
            if (f->pos == nb) { f->pos = 0u; f->stage++; }
        }
    }
}

COLD_TEXT static uint32_t cr_fft_ops(uint32_t lg) {
    const uint32_t C = cr_min(CR_CHUNK_LG, lg), n = 1u << lg;
    uint32_t ops = n * CR_W_FILL + (n / 4u) * (C / 2u) * CR_W_R4 + (C & 1u) * (n / 2u) * CR_W_BF;
    uint32_t rest = lg - C;
    ops += (rest / 2u) * (n / 4u) * CR_W_BF2 + (rest & 1u) * (n / 2u) * CR_W_BF1;
    return ops;
}

/* Real-FFT split: w holds Z = FFT_M(x[2n] + j x[2n+1]) (M = 2^lgm); writes bins k and M - k of
 * X = FFT_2M(x) for k in [k0, k1), k <= M/2, as fp16 at dst[st * k]. */
COLD_TEXT static void cr_post(const float *tws, const float *w, uint32_t lgm, cr_h *dst, uint32_t st,
                              uint32_t k0, uint32_t k1) {
    const uint32_t m = 1u << lgm;
    const float *tw = tws + 2u * (m - 1u); /* exp(-2 pi i k / 2M) */
    for (uint32_t k = k0; k < k1; k++) {
        if (k == 0u) {
            dst[0] = cr_f16(w[0] + w[1]);
            dst[1] = (cr_h)0.0f;
            dst[st * m] = cr_f16(w[0] - w[1]);
            dst[st * m + 1u] = (cr_h)0.0f;
            continue;
        }
        if ((k & 3u) == 0u) { CR_PF(&w[2u * k + 16u]); CR_PF(&w[2u * (m - k) - 16u]); }
        float ar = w[2u * k], ai = w[2u * k + 1u];
        float br = w[2u * (m - k)], bi = -w[2u * (m - k) + 1u];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        float or_ = 0.5f * (ai - bi), oi = -0.5f * (ar - br);
        float wr = tw[2u * k], wi = tw[2u * k + 1u];
        float tr = or_ * wr - oi * wi, ti = or_ * wi + oi * wr;
        dst[st * k] = cr_f16(er + tr);
        dst[st * k + 1u] = cr_f16(ei + ti);
        dst[st * (m - k)] = cr_f16(er - tr);
        dst[st * (m - k) + 1u] = cr_f16(ti - ei);
    }
}

/* acc[k] = sum over the stored partitions p of X[head - p][k] * H[p][k], for k in [k0, k1). */
COLD_TEXT static void cr_cmac(cr_lvl_t *L, uint32_t k0, uint32_t k1) {
    const uint32_t nf = L->filled, parts = L->parts;
    const uint32_t *xw[32];
    const uint32_t *hw = (const uint32_t *)(const void *)L->H;
    const uint32_t hsw = L->hs_h / 2u;
    uint32_t np = cr_min(nf, 32u);
    for (uint32_t p = 0u; p < np; p++) {
        uint32_t xs = (L->head + parts - p) % parts;
        xw[p] = (const uint32_t *)(const void *)&L->X[(size_t)xs * L->xs_h];
    }
    for (uint32_t k = k0; k < k1; k++) {
        float lr = 0.0f, li = 0.0f, rr = 0.0f, ri = 0.0f;
        const uint32_t *hk = &hw[2u * k];
        for (uint32_t p = 0u; p < np; p++, hk += hsw) {
            float xr, xi, hlr, hli, hrr, hri;
            cr_h2f(xw[p][k], &xr, &xi);
            cr_h2f(hk[0], &hlr, &hli);
            cr_h2f(hk[1], &hrr, &hri);
            lr += xr * hlr - xi * hli;
            li += xr * hli + xi * hlr;
            rr += xr * hrr - xi * hri;
            ri += xr * hri + xi * hrr;
        }
        float *a = &L->acc[4u * k];
        a[0] = lr; a[1] = li; a[2] = rr; a[3] = ri;
    }
}

COLD_TEXT static uint32_t cr_job_ops(const cr_lvl_t *L) {
    return cr_fft_ops(L->lg - 1u) + (L->N / 4u + 1u) * CR_W_POST + L->parts * L->bins * CR_W_MAC +
           cr_fft_ops(L->lg) + (2u * L->P) * CR_W_OLA;
}

COLD_TEXT static void cr_job_start(cr_lvl_t *L, uint32_t t0, uint32_t pd) {
    L->t0 = t0;
    L->pd = pd;
    L->pos = 0u;
    L->job_cyc = 0u;
    memset(&L->f, 0, sizeof(L->f));
    L->phase = JP_FWD;
}

COLD_TEXT static void cr_job_run(cr_t *g, cr_lvl_t *L, uint32_t budget) {
    uint32_t left = budget;
    while (L->phase != JP_IDLE) {
        if (left == 0u) return;
        switch (L->phase) {
        case JP_FWD: {
            cr_fill_t fl = { CR_FILL_REAL, g->in_ring, L->t0 - L->P - L->pd, CR_MASK, L->P };
            if (!cr_fft_job(g->tws, NULL, L->w, L->lg - 1u, 0, &fl, &L->f, &left)) return;
            L->head = (L->head + 1u) % L->parts; /* the oldest slot: the last job has finished with it */
            if (L->filled < L->parts) L->filled++;
            L->phase = JP_POST;
            L->pos = 0u;
            break;
        }
        case JP_POST: {
            const uint32_t kend = L->N / 4u + 1u;
            uint32_t n = cr_min(kend - L->pos, cr_max1(left / CR_W_POST));
            cr_post(g->tws, L->w, L->lg - 1u, &L->X[(size_t)L->head * L->xs_h], 2u, L->pos, L->pos + n);
            L->pos += n;
            left = cr_sub(left, n * CR_W_POST);
            if (L->pos == kend) { L->phase = JP_CMAC; L->pos = 0u; }
            break;
        }
        case JP_CMAC: {
            /* Per bin, all partitions with the sums in registers; X slot for partition p is head - p. */
            const uint32_t bins = L->bins, nf = L->filled;
            const uint32_t n = cr_min(bins - L->pos, cr_max1(left / (CR_W_MAC * nf)));
            cr_cmac(L, L->pos, L->pos + n);
            L->pos += n;
            left = cr_sub(left, n * nf * CR_W_MAC);
            if (L->pos == bins) { L->phase = JP_INV; memset(&L->f, 0, sizeof(L->f)); }
            break;
        }
        case JP_INV: {
            cr_fill_t fl = { CR_FILL_ACC, NULL, 0u, 0u, 0u };
            if (!cr_fft_job(g->tws, L->acc, L->w, L->lg, 1, &fl, &L->f, &left)) return;
            L->phase = JP_OLA;
            L->pos = 0u;
            break;
        }
        case JP_OLA: {
            const uint32_t total = 2u * L->P - 1u;
            const float inv_n = 1.0f / (float)L->N;
            uint32_t n = cr_min(total - L->pos, cr_max1(left / CR_W_OLA));
            uint32_t base = L->t0 - L->P + L->S;
            for (uint32_t i = L->pos; i < L->pos + n; i++) {
                uint32_t o = (base + i) & CR_MASK;
                if ((i & 3u) == 0u) { CR_PF(&L->w[2u * i + 32u]); CR_PF(&g->out_l[(o + 16u) & CR_MASK]); CR_PF(&g->out_r[(o + 16u) & CR_MASK]); }
                g->out_l[o] += L->w[2u * i] * inv_n;
                g->out_r[o] += L->w[2u * i + 1u] * inv_n;
            }
            L->pos += n;
            left = cr_sub(left, n * CR_W_OLA);
            if (L->pos == total) L->phase = JP_IDLE;
            break;
        }
        default:
            L->phase = JP_IDLE;
            break;
        }
    }
}

/* Overload fallback for a background level that missed its deadline: rather than stall the audio
 * block for the rest of the job (millions of cycles on the last level), drop this segment. The input
 * spectrum slot is still advanced (zeroed if the job had not stored it), so the delay line stays
 * aligned; the cost is one segment missing from that level's part of the tail. */
COLD_TEXT static void cr_job_drop(cr_lvl_t *L) {
    if (L->phase == JP_FWD) {
        L->head = (L->head + 1u) % L->parts;
        if (L->filled < L->parts) L->filled++;
    }
    if (L->phase == JP_FWD || L->phase == JP_POST)
        memset(&L->X[(size_t)L->head * L->xs_h], 0, (size_t)L->xs_h * sizeof(cr_h));
    L->phase = JP_IDLE;
}

/* Slot stride in fp16 values for n of them: whole cache lines, and past one 8 KB cache way an odd
 * line count mod 256 (= 1), so the partitions' streams in cr_cmac sit in different sets of the
 * 4-way D-cache instead of all aliasing to the same ones. */
COLD_TEXT static uint32_t cr_stride(uint32_t n) {
    uint32_t lines = (n * (uint32_t)sizeof(cr_h) + 31u) / 32u;
    if (lines >= 256u) lines += (257u - lines % 256u) % 256u;
    return lines * 32u / (uint32_t)sizeof(cr_h);
}

COLD_TEXT static size_t cr_x_bytes(const cr_lvl_t *L, uint32_t l) {
    size_t x = (size_t)L->parts_max * L->xs_h * sizeof(cr_h);
    if (l == CR_LEVELS - 1u && x < 2u * (size_t)CONV_REV_MAX_SAMPLES * sizeof(float))
        x = 2u * (size_t)CONV_REV_MAX_SAMPLES * sizeof(float); /* doubles as the upload staging */
    return x;
}

COLD_TEXT int conv_rev_init(void) {
    if (g_cr) return 1;
    if (!sdram_ok()) return 0;
    cr_lvl_t lv[CR_LEVELS];
    size_t need = sizeof(cr_t) + (CR_NMAX - 1u) * 2u * sizeof(float) + 3u * CR_RING * sizeof(float) + 32u * 16u;
    memset(lv, 0, sizeof(lv));
    for (uint32_t l = 0u; l < CR_LEVELS; l++) {
        cr_lvl_t *L = &lv[l];
        L->P = (uint32_t)CR_B << CR_LVL_SHIFT(l);
        L->lg = 1u;
        while ((1u << L->lg) < 2u * L->P) L->lg++;
        L->N = 1u << L->lg;
        L->bins = L->N / 2u + 1u;
        L->S = (l == 0u) ? 0u : 2u * L->P;
        L->So = (l < CR_FIRST) ? 0u : L->S - CR_WET_DELAY;
        L->xs_h = cr_stride(2u * L->bins);
        L->hs_h = cr_stride(4u * L->bins);
    }
    for (uint32_t l = 0u; l < CR_LEVELS; l++) {
        cr_lvl_t *L = &lv[l];
        uint32_t end = (l + 1u < CR_LEVELS) ? lv[l + 1u].So : CR_MAXI;
        L->parts_max = (l >= CR_FIRST && end > L->So) ? (end - L->So + L->P - 1u) / L->P : 0u;
        if (!L->parts_max) continue;
        if (L->parts_max > CR_PARTS_MAX) return 0;
        need += (size_t)L->parts_max * L->hs_h * sizeof(cr_h) + cr_x_bytes(L, l) +
                (2u * L->N + 4u * L->bins) * sizeof(float) + 4u * 32u;
    }
    if (sdram_bytes_free() < need + 0x400000u) return 0; /* leave the looper at least 4 MB */
    cr_t *g = (cr_t *)sdram_alloc(sizeof(cr_t));
    if (!g) return 0;
    memset(g, 0, sizeof(*g));
    g->tws = (float *)sdram_alloc((CR_NMAX - 1u) * 2u * sizeof(float));
    g->in_ring = (float *)sdram_alloc(CR_RING * sizeof(float));
    g->out_l = (float *)sdram_alloc(CR_RING * sizeof(float));
    g->out_r = (float *)sdram_alloc(CR_RING * sizeof(float));
    if (!g->tws || !g->in_ring || !g->out_l || !g->out_r) return 0;
    for (uint32_t l = 0u; l < CR_LEVELS; l++) {
        cr_lvl_t *L = &g->L[l];
        *L = lv[l];
        if (!L->parts_max) continue;
        L->H = (cr_h *)sdram_alloc((size_t)L->parts_max * L->hs_h * sizeof(cr_h));
        L->X = (cr_h *)sdram_alloc(cr_x_bytes(L, l));
        L->w = (float *)sdram_alloc(2u * L->N * sizeof(float));
        L->acc = (float *)sdram_alloc(4u * L->bins * sizeof(float));
        if (!L->H || !L->X || !L->w || !L->acc) return 0;
    }
    g->stage = (float *)(void *)g->L[CR_LEVELS - 1u].X;
    for (uint32_t s = 0u; s < CR_NMAX_LOG2; s++) {
        float *t = &g->tws[2u * ((1u << s) - 1u)];
        for (uint32_t p = 0u; p < (1u << s); p++) {
            float c, sn;
            cr_sincos(p << (CR_NMAX_LOG2 - 1u - s), &c, &sn);
            t[2u * p] = c;
            t[2u * p + 1u] = -sn;
        }
    }
    g->owner = -1;
    g->state = CONV_REV_EMPTY;
    g->bytes = need;
    g_cr = g;
#ifdef TONEX_PEDAL_IK129
    size_t bank_bytes = CONV_REV_FAVORITES * sizeof(*g->bank);
    if (sdram_bytes_free() >= bank_bytes + 0x400000u) {
        g->bank = sdram_alloc(bank_bytes);
        if (g->bank) g->bytes += bank_bytes;
    }
#endif
    return 1;
}

COLD_TEXT size_t conv_rev_sdram_bytes(void) { return g_cr ? g_cr->bytes : 0u; }

COLD_TEXT void conv_rev_begin_block(void) {
    if (g_cr) g_cr->blk++;
}

COLD_TEXT static void cr_reset_run(cr_t *g) {
    for (uint32_t l = 0u; l < CR_LEVELS; l++) {
        cr_lvl_t *L = &g->L[l];
        L->phase = JP_IDLE;
        L->head = L->filled = L->cnt = 0u;
        L->job_cyc = L->cyc_budget = L->est = 0u;
    }
    g->t = 0u;
    g->n48 = 0u;
    memset(g->dh, 0, sizeof(g->dh));
    memset(g->uh_l, 0, sizeof(g->uh_l));
    memset(g->uh_r, 0, sizeof(g->uh_r));
    g->clear_pos = 0u;
    g->lp_l = g->lp_r = 0.0f;
    g->run = 1u;
}

COLD_TEXT static void cr_stat(cr_t *g, uint32_t i, uint32_t cyc) {
    g->st_sum[i] += cyc;
    if (cyc > g->st_max[i]) g->st_max[i] = cyc;
}

COLD_TEXT void conv_rev_process(int sidx, float l[DSP_BLOCK_SIZE], float r[DSP_BLOCK_SIZE], const fx_block_t *b) {
    cr_t *g = g_cr;
    if (!g || !b || g->state != CONV_REV_READY) return;
    const uint32_t c_in = CR_CYC();
    /* One engine: the first IR Reverb block in the chain owns it, a second one passes through. */
    if (g->owner != (int8_t)sidx) {
        if (g->owner >= 0 && g->owner_blk + 1u >= g->blk) return;
        g->owner = (int8_t)sidx;
        g->run = 0u;
    }
    if (g->last_run_blk + 1u != g->blk) g->run = 0u; /* bypassed for a while: start clean */
    g->last_run_blk = g->owner_blk = g->blk;

    float mix = (float)(b->p[3] & 0x7Fu) * (1.0f / 127.0f);
    float dry_g = (mix <= 0.5f) ? 1.0f : 2.0f * (1.0f - mix);
    float wet_g = (mix <= 0.5f) ? 2.0f * mix : 1.0f;
    wet_g *= db_to_lin_approx(((float)(b->p[2] & 0x7Fu) - 64.0f) * (12.0f / 63.5f));
    uint32_t pd = ((uint32_t)(b->p[0] & 0x7Fu) * CR_PD_MAX) / 127u;
    pd = (pd > CR_WET_DELAY) ? pd - CR_WET_DELAY : 0u; /* pre-delay includes the wet delay */
    uint8_t tone = b->p[1] & 0x7Fu;
    float a = 1.0f;
    if (tone < 127u) {
        float fc = 1000.0f * fast_exp2((float)tone * (4.321928f / 127.0f)); /* 1 .. 20 kHz */
        a = 1.0f - fast_exp2(-fc * (6.2831853f / 48000.0f) * 1.442695f);
    }

    if (g->run == 0u) cr_reset_run(g);
    if (g->run == 1u) {
        uint32_t n = cr_min(CR_CLEAR_N, CR_RING - g->clear_pos);
        memset(&g->in_ring[g->clear_pos], 0, n * sizeof(float));
        memset(&g->out_l[g->clear_pos], 0, n * sizeof(float));
        memset(&g->out_r[g->clear_pos], 0, n * sizeof(float));
        g->clear_pos += n;
        if (g->clear_pos >= CR_RING) g->run = 2u;
        for (int i = 0; i < DSP_BLOCK_SIZE; i++) { l[i] *= dry_g; r[i] *= dry_g; }
        return;
    }

    /* Decimate: engine sample k = the filtered 48 kHz input at CR_D k + CR_D - 1. */
    const uint32_t n0 = g->n48;
    for (int i = 0; i < DSP_BLOCK_SIZE; i++) g->dh[(n0 + (uint32_t)i) & (CR_DH - 1u)] = 0.5f * (l[i] + r[i]);
    for (uint32_t k = 0u; k < CR_B; k++) {
        const uint32_t nn = n0 + CR_D * k + CR_D - 1u;
        float acc = 0.0f;
        for (uint32_t j = 0u; j < CR_T; j++) acc += k_cr_fir[j] * g->dh[(nn - j) & (CR_DH - 1u)];
        g->in_ring[(g->t + k) & CR_MASK] = acc;
    }
    g->n48 = n0 + DSP_BLOCK_SIZE;
    g->t += CR_B;
    const uint32_t t = g->t;
    uint32_t c0 = CR_CYC();
    for (uint32_t k = 1u; k < CR_LEVELS; k++) {
        cr_lvl_t *L = &g->L[k];
        if (!L->parts) continue;
        L->cnt += CR_B;
        if (L->cnt >= L->P) {
            L->cnt = 0u;
            if (L->phase != JP_IDLE && k >= CR_BG_FIRST) { /* late background job: drop it */
                cr_job_drop(L);
                g->late++;
                L->est = cr_min(2u * (L->est > L->job_cyc ? L->est : L->job_cyc), (L->P / CR_B) * CR_BG_PACE_MAX);
            } else if (L->phase != JP_IDLE) { /* late: finish now (the next budget grows to match) */
                uint32_t cf = CR_CYC();
                cr_job_run(g, L, CR_FORCE);
                L->job_cyc += CR_CYC() - cf;
            } else if (k >= CR_BG_FIRST && L->job_cyc) {
                L->est = L->job_cyc;
            }
            if (L->job_cyc) L->cyc_budget = L->job_cyc / (L->P / CR_B) + L->job_cyc / (L->P / CR_B) / 8u + 2000u;
            if (k >= CR_BG_FIRST && !L->est) L->est = cr_job_ops(L) * 10u;
            cr_job_start(L, t, pd);
        }
        if (L->phase != JP_IDLE && k >= CR_BG_FIRST) {
            /* The main loop runs this job between blocks. When that idle time falls behind the job's
             * schedule (its last measured cost spread over the window), the block makes up the gap. */
            uint32_t due = L->est / (L->P / CR_B) * (L->cnt / CR_B + 1u);
            due += due / 8u;
            uint32_t lim = (due > L->job_cyc) ? cr_min(due - L->job_cyc, CR_BG_PACE_MAX) : 0u;
            if (L->P - L->cnt <= 2u * CR_B) {
                if (lim < CR_ASSIST_CYC) lim = CR_ASSIST_CYC;
                g->assist++;
            }
            if (lim) {
                uint32_t cs = CR_CYC();
                while (L->phase != JP_IDLE && CR_CYC() - cs < lim) cr_job_run(g, L, CR_SLICE);
                L->job_cyc += CR_CYC() - cs;
            }
        } else if (L->phase != JP_IDLE) {
            /* Even spread in time: work until this block's share of the last job's cycles is
             * used (the op quota until a job has been measured). */
            uint32_t cs = CR_CYC();
            if (!L->cyc_budget) cr_job_run(g, L, L->quota);
            else
                while (L->phase != JP_IDLE && CR_CYC() - cs < L->cyc_budget) cr_job_run(g, L, CR_SLICE);
            L->job_cyc += CR_CYC() - cs;
        }
        uint32_t c1 = CR_CYC();
        cr_stat(g, k, c1 - c0);
        c0 = c1;
    }
    if (g->L[0].parts) {
        cr_job_start(&g->L[0], t, pd);
        cr_job_run(g, &g->L[0], CR_FORCE);
    }
    cr_stat(g, 0u, CR_CYC() - c0);

    for (uint32_t k = 0u; k < CR_B; k++) { /* this block's wet samples (x CR_D: zero-stuffing gain) */
        const uint32_t ti = t - CR_B + k, o = ti & CR_MASK;
        g->uh_l[ti & (CR_UH - 1u)] = (float)CR_D * g->out_l[o];
        g->uh_r[ti & (CR_UH - 1u)] = (float)CR_D * g->out_r[o];
        g->out_l[o] = 0.0f;
        g->out_r[o] = 0.0f;
    }

    /* Interpolate: wet engine sample k sits at 48 kHz position CR_D k + CR_D - 1. */
    float lp_l = g->lp_l, lp_r = g->lp_r;
    for (int i = 0; i < DSP_BLOCK_SIZE; i++) {
        const int32_t m = (int32_t)(n0 + (uint32_t)i) - (int32_t)(CR_D - 1u);
        float wl = 0.0f, wr = 0.0f;
        if (m >= 0) {
            uint32_t k = (uint32_t)m / CR_D;
            for (uint32_t j = (uint32_t)m - CR_D * k; j < CR_T; j += CR_D, k--) {
                const float c = k_cr_fir[j];
                wl += c * g->uh_l[k & (CR_UH - 1u)];
                wr += c * g->uh_r[k & (CR_UH - 1u)];
            }
        }
        lp_l += a * (wl - lp_l);
        lp_r += a * (wr - lp_r);
        l[i] = l[i] * dry_g + lp_l * wet_g;
        r[i] = r[i] * dry_g + lp_r * wet_g;
    }
    if (!cr_finite(lp_l) || !cr_finite(lp_r)) { lp_l = lp_r = 0.0f; g->run = 0u; }
    g->lp_l = lp_l;
    g->lp_r = lp_r;
    cr_stat(g, CR_LEVELS, CR_CYC() - c_in);
    if (++g->st_n >= 1024u) {
        for (uint32_t i = 0u; i <= CR_LEVELS; i++) {
            g->st_avg_pub[i] = g->st_sum[i] / g->st_n;
            g->st_max_pub[i] = g->st_max[i];
            g->st_sum[i] = g->st_max[i] = 0u;
        }
        g->bg_max_pub = g->bg_max;
        g->bg_max = 0u;
        g->st_n = 0u;
    }
}

/* ---------------------------------------------------------------- upload + spectrum build */

COLD_TEXT int conv_rev_upload_begin(uint32_t len, uint8_t channels) {
    cr_t *g = g_cr;
    if (!g || len == 0u || len > CONV_REV_MAX_SAMPLES || channels < 1u || channels > 2u) return 0;
    g->state = CONV_REV_UPLOAD; /* the engine stops reading the spectra and the last level's X */
#ifdef TONEX_PEDAL_IK129
    g->selected = g->saving = g->recalling = 0u;
#endif
    g->len = len;
    g->channels = channels;
    g->received = 0u;
    return 1;
}

COLD_TEXT int conv_rev_upload_put(uint8_t ch, uint32_t offset, const float *pcm, uint32_t n) {
    cr_t *g = g_cr;
    if (!g || g->state != CONV_REV_UPLOAD || ch >= g->channels || offset > g->len || n > g->len - offset) return 0;
    memcpy(&g->stage[(size_t)ch * CONV_REV_MAX_SAMPLES + offset], pcm, n * sizeof(float));
    g->received += n;
    return 1;
}

COLD_TEXT int conv_rev_upload_commit(void) {
    cr_t *g = g_cr;
    if (!g || g->state != CONV_REV_UPLOAD || g->received < g->len * g->channels) return 0;
    g->leni = cr_min((g->len + CR_T / 2u + CR_D * CR_IRQ + CR_D - 1u) / CR_D, CR_MAXI);
    for (uint32_t l = 0u; l < CR_LEVELS; l++) {
        cr_lvl_t *L = &g->L[l];
        uint32_t p = (g->leni > L->So) ? (g->leni - L->So + L->P - 1u) / L->P : 0u;
        L->parts = cr_min(p, L->parts_max);
        L->quota = cr_job_ops(L) / (L->P / CR_B) + 64u;
    }
    g->b_dec = 1u;
    g->b_dch = 0u;
    g->b_di = 0u;
    g->b_lvl = g->b_ch = g->b_phase = 0u;
    g->b_part = g->b_pos = 0u;
    memset(&g->b_f, 0, sizeof(g->b_f));
    g->state = CONV_REV_BUILDING;
    return 1;
}

#ifdef TONEX_PEDAL_IK129
COLD_TEXT int conv_rev_favorite_begin(uint32_t len, uint8_t channels, uint8_t slot, const uint8_t label[8]) {
    cr_t *g = g_cr;
    if (!g || !g->bank || slot != g->count + 1u || slot > CONV_REV_FAVORITES ||
        !conv_rev_upload_begin(len, channels)) return 0;
    g->saving = slot;
    memcpy(g->favorite[slot - 1u].label, label, 8u);
    return 1;
}

COLD_TEXT int conv_rev_select(uint8_t slot) {
    cr_t *g = g_cr;
    if (!g || !slot || slot > g->count || g->state == CONV_REV_UPLOAD || g->saving) return 0;
    if (slot == g->selected) return 1;
    uint32_t i = slot - 1u;
    if (!conv_rev_upload_begin(g->favorite[i].len, g->favorite[i].channels)) return 0;
    g->received = g->len * g->channels;
    g->selected = slot;
    g->recalling = 1u;
    return conv_rev_upload_commit();
}

COLD_TEXT const char *conv_rev_step(int delta) {
    cr_t *g = g_cr;
    if (!g || !g->count) return "NO IR";
    int start = g->selected ? g->selected - 1 : (delta > 0 ? -1 : 0);
    int i = (start + delta % g->count + g->count) % g->count;
    return conv_rev_select((uint8_t)(i + 1)) ? g->favorite[i].label : "IR BUSY";
}
#endif

COLD_TEXT void conv_rev_clear(void) {
    if (!g_cr) return;
    g_cr->state = CONV_REV_EMPTY;
#ifdef TONEX_PEDAL_IK129
    g_cr->selected = g_cr->saving = g_cr->recalling = 0u;
#endif
}

/* One slice of the spectrum build: per level, partition and channel, a real FFT of that piece of
 * the IR into H (a mono IR fills both sides). */
COLD_TEXT int conv_rev_build_step(void) {
    cr_t *g = g_cr;
    if (!g || g->state != CONV_REV_BUILDING) return 0;
    if (g->b_dec) { /* IR to the engine rate in place: y[i] = D sum h[j] x[D (i - CR_IRQ) + 31 - j] */
        float *x = &g->stage[(size_t)g->b_dch * CONV_REV_MAX_SAMPLES];
        const uint32_t end = cr_min(g->b_di + 256u, g->leni);
        for (uint32_t i = g->b_di; i < end; i++) {
#ifdef TONEX_PEDAL_IK129
            if (g->recalling) {
                x[i] = (float)g->bank[g->selected - 1u][g->b_dch][i];
                continue;
            }
#endif
            float acc = 0.0f;
            for (uint32_t j = 0u; j < CR_T; j++) {
                int32_t m = (int32_t)(CR_D * i + CR_T / 2u) - (int32_t)(CR_D * CR_IRQ) - (int32_t)j;
                if (m >= 0 && (uint32_t)m < g->len) acc += k_cr_fir[j] * x[m];
            }
            acc *= (float)CR_D;
#ifdef TONEX_PEDAL_IK129
            if (g->saving) g->bank[g->saving - 1u][g->b_dch][i] = cr_f16(acc);
#endif
            if (i < CR_HEAD) g->b_head[i] = acc; else x[i] = acc;
        }
        g->b_di = end;
        if (end == g->leni) {
#ifdef TONEX_PEDAL_IK129
            if (!g->recalling)
#endif
                memcpy(x, g->b_head, cr_min(CR_HEAD, g->leni) * sizeof(float));
            g->b_di = 0u;
            if (++g->b_dch >= g->channels) g->b_dec = 0u;
        }
        return 1;
    }
    while (g->b_lvl < CR_LEVELS && g->b_part >= g->L[g->b_lvl].parts) {
        g->b_lvl++;
        g->b_part = 0u;
    }
    if (g->b_lvl >= CR_LEVELS) {
#ifdef TONEX_PEDAL_IK129
        if (g->saving) {
            g->favorite[g->saving - 1u].len = g->len;
            g->favorite[g->saving - 1u].channels = g->channels;
            g->selected = g->count = g->saving;
        }
        g->saving = g->recalling = 0u;
#endif
        g->run = 0u;
        g->owner = -1;
        g->state = CONV_REV_READY;
        return 1;
    }
    cr_lvl_t *L = &g->L[g->b_lvl];
    uint32_t left = CR_BUILD_OPS;
    if (g->b_phase == 0u) {
        uint32_t start = L->So + g->b_part * L->P;
        cr_fill_t fl = { CR_FILL_REAL, &g->stage[(size_t)g->b_ch * CONV_REV_MAX_SAMPLES], start, 0xFFFFFFFFu,
                         cr_min(L->P, g->leni - start) };
        if (!cr_fft_job(g->tws, NULL, L->w, L->lg - 1u, 0, &fl, &g->b_f, &left)) return 1;
        g->b_phase = 1u;
        g->b_pos = 0u;
        return 1;
    }
    const uint32_t kend = L->N / 4u + 1u;
    cr_h *h = &L->H[(size_t)g->b_part * L->hs_h];
    uint32_t n = cr_min(kend - g->b_pos, left / CR_W_POST);
    cr_post(g->tws, L->w, L->lg - 1u, h + 2u * g->b_ch, 4u, g->b_pos, g->b_pos + n);
    if (g->channels == 1u) cr_post(g->tws, L->w, L->lg - 1u, h + 2u, 4u, g->b_pos, g->b_pos + n);
    g->b_pos += n;
    if (g->b_pos < kend) return 1;
    g->b_phase = 0u;
    memset(&g->b_f, 0, sizeof(g->b_f));
    if (++g->b_ch >= g->channels) { g->b_ch = 0u; g->b_part++; }
    return 1;
}

COLD_TEXT int conv_rev_bg_step(void) {
    cr_t *g = g_cr;
    if (!g) return 0;
    if (g->state == CONV_REV_BUILDING) return conv_rev_build_step();
    if (g->state != CONV_REV_READY || g->run != 2u) return 0;
    cr_lvl_t *L = NULL;
    for (uint32_t k = CR_BG_FIRST; k < CR_LEVELS; k++) { /* earliest deadline first */
        cr_lvl_t *c = &g->L[k];
        if (c->phase != JP_IDLE && (!L || c->P - c->cnt < L->P - L->cnt)) L = c;
    }
    if (!L) return 0;
    uint32_t cs = CR_CYC();
    while (L->phase != JP_IDLE && CR_CYC() - cs < CR_BG_CYC) cr_job_run(g, L, CR_SLICE);
    uint32_t c = CR_CYC() - cs;
    L->job_cyc += c;
    g->st_sum[L - g->L] += c; /* per-level averages include idle-time work */
    if (c > g->bg_max) g->bg_max = c;
    return 1;
}

COLD_TEXT void conv_rev_get_status(conv_rev_status_t *s) {
    memset(s, 0, sizeof(*s));
    s->max_len = CONV_REV_MAX_SAMPLES;
    if (!g_cr) { s->state = CONV_REV_NO_MEM; return; }
    s->state = g_cr->state;
    s->channels = g_cr->channels;
    s->len = g_cr->len;
    s->received = g_cr->received;
#ifdef TONEX_PEDAL_IK129
    s->capacity = g_cr->bank ? CONV_REV_FAVORITES : 0u;
    s->count = g_cr->count;
    s->selected = g_cr->selected;
#endif
    for (uint32_t i = 0u; i <= CR_LEVELS; i++) {
        s->cyc_avg[i] = g_cr->st_avg_pub[i];
        s->cyc_max[i] = g_cr->st_max_pub[i];
    }
    s->late = g_cr->late;
    s->assist = g_cr->assist;
    s->bg_max = g_cr->bg_max_pub;
    for (uint32_t i = 0u; i < 3u; i++) s->job_est[i] = g_cr->L[CR_BG_FIRST + i].est;
}
