/* TurboQuant_mse scores on the CPU, straight from bit-plane codes (AgentMem Phase 2 · B2).
 *
 * planes: (b, W, ·) int32 — plane k, word w holds bit k of 32 coordinates, memory index fastest (turboquant/fastsearch.py);
 * `stride` elements between consecutive (plane, word) rows (≥ n: a buffer with spare capacity), n memories in use.
 * Coordinates are taken g at a time (b = 1 → 8, 2 → 4, 3 → 2, 4 → 2); for each group the b planes give a (g·b)-bit
 * index into a per-question lookup table lut[G][E] (G = W·32/g groups, E = 2^(g·b) entries) holding
 * Σ_t (Πq)_t · c[code_t]. Plane-major index: bits [k·g, k·g + g) hold plane k's bits of the group's g coordinates.
 * score = norm · Σ_groups lut[group][index]; all memories (rows == NULL) or a list of rows. OpenMP over blocks.
 *
 * Two layouts of the same words: plane-wise (above; tq_scores) and memory-wise (tq_scores_mem): codes (n, b·W) int32,
 * one memory's words side by side, word (k, w) at k·W + w — a memory picked from anywhere costs a few neighbouring
 * cache lines instead of b·W separate ones (AgentMem B2b). Same arithmetic in the same order: the same scores.
 *
 * tq_prepare rotates a question and builds its lookup table here rather than with NumPy's matrix product, whose BLAS
 * helper threads go on spinning after it returns and hold cores that the search needs (AgentMem B2b).
 *
 * tq_rescore re-checks candidates: exact float64 scores against float16 vectors read from files.
 *
 * Two implementations give bit-for-bit the same scores (one float32 accumulator per memory, the groups added in the
 * same order): a portable one (impl 0, vectorized by the compiler) and, where the compiler targets AVX2, one with
 * AVX2 gathers that keeps 16 memories' accumulators in registers (impl 1). The loader times both and keeps the faster.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if !defined(_WIN32)
#include <errno.h>
#include <unistd.h>
#endif

#define BLOCK 256

int tq_has_avx2(void)
{
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

/* ---------------------------------------------------------------------------------------- portable */
static void scores_portable(const int32_t* planes, int64_t n, int64_t stride, int b, int W, int g, const float* lut,
                            const float* norms, const int64_t* rows, int64_t nrows, float* out, int threads)
{
    const int per_word = 32 / g;
    const int E = 1 << (g * b);
    const uint32_t gmask = (1u << g) - 1u;
    const int64_t m = rows ? nrows : n;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t s = 0; s < m; s += BLOCK) {
        const int64_t cnt = (s + BLOCK < m ? s + BLOCK : m) - s;
        float acc[BLOCK];
        uint32_t wk[8][BLOCK];
        memset(acc, 0, sizeof(acc));
        for (int w = 0; w < W; w++) {
            for (int k = 0; k < b; k++) {
                const int32_t* P = planes + ((int64_t)k * W + w) * stride;
                if (rows) for (int64_t i = 0; i < cnt; i++) wk[k][i] = (uint32_t)P[rows[s + i]];
                else      for (int64_t i = 0; i < cnt; i++) wk[k][i] = (uint32_t)P[s + i];
            }
            for (int p = 0; p < per_word; p++) {
                const float* L = lut + (int64_t)(w * per_word + p) * E;
                const int pos = p * g;
                for (int64_t i = 0; i < cnt; i++) {
                    uint32_t idx = (wk[0][i] >> pos) & gmask;
                    for (int k = 1; k < b; k++) idx |= ((wk[k][i] >> pos) & gmask) << (k * g);
                    acc[i] += L[idx];
                }
            }
        }
        for (int64_t i = 0; i < cnt; i++) out[s + i] = acc[i] * norms[rows ? rows[s + i] : s + i];
    }
}

/* ---------------------------------------------------------------------------------------- AVX2 */
#if defined(__AVX2__)
/* 16 memories whose word (k, w) is at src[(k·W + w)·ld + j], j < 16 → acc[0..15]. */
#define DEF_RUN16(B, G)                                                                                            \
static inline void run16_b##B(const int32_t* src, int64_t ld, int W, const float* lut, float* acc)               \
{                                                                                                                  \
    enum { PW = 32 / G, E = 1 << (G * B) };                                                                        \
    const __m256i gm = _mm256_set1_epi32((1 << G) - 1);                                                            \
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();                                                     \
    for (int w = 0; w < W; w++) {                                                                                  \
        __m256i x0[B], x1[B];                                                                                      \
        for (int k = 0; k < B; k++) {                                                                              \
            const int32_t* P = src + ((int64_t)k * W + w) * ld;                                                    \
            x0[k] = _mm256_loadu_si256((const __m256i*)P);                                                         \
            x1[k] = _mm256_loadu_si256((const __m256i*)(P + 8));                                                   \
        }                                                                                                          \
        const float* L = lut + (int64_t)w * PW * E;                                                                \
        for (int p = 0; p < PW; p++, L += E) {                                                                     \
            __m256i i0 = _mm256_and_si256(x0[0], gm), i1 = _mm256_and_si256(x1[0], gm);                            \
            for (int k = 1; k < B; k++) {                                                                          \
                i0 = _mm256_or_si256(i0, _mm256_slli_epi32(_mm256_and_si256(x0[k], gm), k * G));                   \
                i1 = _mm256_or_si256(i1, _mm256_slli_epi32(_mm256_and_si256(x1[k], gm), k * G));                   \
            }                                                                                                      \
            for (int k = 0; k < B; k++) {                                                                          \
                x0[k] = _mm256_srli_epi32(x0[k], G);                                                               \
                x1[k] = _mm256_srli_epi32(x1[k], G);                                                               \
            }                                                                                                      \
            a0 = _mm256_add_ps(a0, _mm256_i32gather_ps(L, i0, 4));                                                 \
            a1 = _mm256_add_ps(a1, _mm256_i32gather_ps(L, i1, 4));                                                 \
        }                                                                                                          \
    }                                                                                                              \
    _mm256_storeu_ps(acc, a0);                                                                                     \
    _mm256_storeu_ps(acc + 8, a1);                                                                                 \
}
DEF_RUN16(1, 8)
DEF_RUN16(2, 4)
DEF_RUN16(3, 2)
DEF_RUN16(4, 2)

static inline void run16(int b, const int32_t* src, int64_t ld, int W, const float* lut, float* acc)
{
    switch (b) {
        case 1: run16_b1(src, ld, W, lut, acc); break;
        case 2: run16_b2(src, ld, W, lut, acc); break;
        case 3: run16_b3(src, ld, W, lut, acc); break;
        default: run16_b4(src, ld, W, lut, acc); break;
    }
}

#define GBLK 64
static void scores_avx2(const int32_t* planes, int64_t n, int64_t stride, int b, int W, const float* lut,
                        const float* norms, const int64_t* rows, int64_t nrows, float* out, int threads)
{
    const int64_t m = rows ? nrows : n;
    const int64_t nb = (m + GBLK - 1) / GBLK;
    const int bw = b * W;
    #pragma omp parallel num_threads(threads)
    {
        int32_t* gb = (int32_t*)malloc((size_t)bw * GBLK * sizeof(int32_t));   /* a block's words, zero-padded */
        float acc[16];
        #pragma omp for schedule(static)
        for (int64_t blk = 0; blk < nb; blk++) {
            const int64_t s = blk * GBLK;
            const int64_t cnt = (s + GBLK < m ? s + GBLK : m) - s;
            const int32_t* src;
            int64_t ld;
            if (rows || cnt < GBLK) {
                for (int r = 0; r < bw; r++) {
                    const int32_t* P = planes + (int64_t)r * stride;
                    int32_t* D = gb + (int64_t)r * GBLK;
                    if (rows) for (int64_t i = 0; i < cnt; i++) D[i] = P[rows[s + i]];
                    else      for (int64_t i = 0; i < cnt; i++) D[i] = P[s + i];
                    for (int64_t i = cnt; i < GBLK; i++) D[i] = 0;
                }
                src = gb;
                ld = GBLK;
            } else {
                src = planes + s;
                ld = stride;
            }
            for (int64_t i = 0; i < cnt; i += 16) {
                run16(b, src + i, ld, W, lut, acc);
                const int64_t e = cnt - i < 16 ? cnt - i : 16;
                for (int64_t j = 0; j < e; j++) out[s + i + j] = acc[j] * norms[rows ? rows[s + i + j] : s + i + j];
            }
        }
        free(gb);
    }
}
#endif

/* ---------------------------------------------------------------------------------------- memory-wise codes */
/* cnt memories (rows[i], or s + i) of b·W words each → D[r·ld + i], zero-padded to ld memories. */
static void load_mem(const int32_t* codes, int bw, const int64_t* rows, int64_t s, int64_t cnt, int64_t ld, int32_t* D)
{
    for (int64_t i = 0; i < cnt; i++) {
        const int32_t* P = codes + (rows ? rows[s + i] : s + i) * bw;
        for (int r = 0; r < bw; r++) D[(int64_t)r * ld + i] = P[r];
    }
    for (int64_t i = cnt; i < ld; i++) for (int r = 0; r < bw; r++) D[(int64_t)r * ld + i] = 0;
}

static void mem_portable(const int32_t* codes, int64_t n, int b, int W, int g, const float* lut, const float* norms,
                         const int64_t* rows, int64_t nrows, float* out, int threads)
{
    const int per_word = 32 / g, E = 1 << (g * b), bw = b * W;
    const uint32_t gmask = (1u << g) - 1u;
    const int64_t m = rows ? nrows : n;
    enum { MB = 64 };
    #pragma omp parallel num_threads(threads)
    {
        int32_t* D = (int32_t*)malloc((size_t)bw * MB * sizeof(int32_t));
        #pragma omp for schedule(static)
        for (int64_t s = 0; s < m; s += MB) {
            const int64_t cnt = (s + MB < m ? s + MB : m) - s;
            float acc[MB];
            memset(acc, 0, sizeof(acc));
            load_mem(codes, bw, rows, s, cnt, MB, D);
            for (int w = 0; w < W; w++) {
                for (int p = 0; p < per_word; p++) {
                    const float* L = lut + (int64_t)(w * per_word + p) * E;
                    const int pos = p * g;
                    for (int64_t i = 0; i < cnt; i++) {
                        uint32_t idx = ((uint32_t)D[(int64_t)w * MB + i] >> pos) & gmask;
                        for (int k = 1; k < b; k++)
                            idx |= (((uint32_t)D[((int64_t)k * W + w) * MB + i] >> pos) & gmask) << (k * g);
                        acc[i] += L[idx];
                    }
                }
            }
            for (int64_t i = 0; i < cnt; i++) out[s + i] = acc[i] * norms[rows ? rows[s + i] : s + i];
        }
        free(D);
    }
}

#if defined(__AVX2__)
/* 8 × 8 int32 transpose: P[i][r], i < 8 memories, r < 8 words → D[r·16 + col + i]. */
static inline void tr8(const int32_t* const* P, int r, int32_t* D)
{
    __m256i a[8], t[8], u[8];
    for (int i = 0; i < 8; i++) a[i] = _mm256_loadu_si256((const __m256i*)(P[i] + r));
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        u[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
        u[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
        u[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int i = 0; i < 4; i++) {
        _mm256_storeu_si256((__m256i*)(D + (int64_t)i * 16), _mm256_permute2x128_si256(u[i], u[i + 4], 0x20));
        _mm256_storeu_si256((__m256i*)(D + (int64_t)(i + 4) * 16), _mm256_permute2x128_si256(u[i], u[i + 4], 0x31));
    }
}

static void mem_avx2(const int32_t* codes, int64_t n, int b, int W, const float* lut, const float* norms,
                     const int64_t* rows, int64_t nrows, float* out, int threads)
{
    const int bw = b * W, bw8 = bw & ~7;
    const int64_t m = rows ? nrows : n;
    #pragma omp parallel num_threads(threads)
    {
        int32_t* D = (int32_t*)malloc((size_t)bw * 16 * sizeof(int32_t));
        float acc[16];
        #pragma omp for schedule(static)
        for (int64_t s = 0; s < m; s += 16) {
            const int64_t cnt = m - s < 16 ? m - s : 16;
            if (cnt == 16) {
                const int32_t* P[16];
                for (int i = 0; i < 16; i++) P[i] = codes + (rows ? rows[s + i] : s + i) * bw;
                if (rows && s + 32 <= m)                               /* the next 16 memories, wherever they are */
                    for (int i = 16; i < 32; i++)
                        for (int r = 0; r < bw; r += 16) _mm_prefetch((const char*)(codes + rows[s + i] * bw + r), _MM_HINT_T0);
                for (int r = 0; r < bw8; r += 8) {
                    tr8(P, r, D + (int64_t)r * 16);
                    tr8(P + 8, r, D + (int64_t)r * 16 + 8);
                }
                for (int r = bw8; r < bw; r++) for (int i = 0; i < 16; i++) D[(int64_t)r * 16 + i] = P[i][r];
            } else {
                load_mem(codes, bw, rows, s, cnt, 16, D);
            }
            run16(b, D, 16, W, lut, acc);
            for (int64_t j = 0; j < cnt; j++) out[s + j] = acc[j] * norms[rows ? rows[s + j] : s + j];
        }
        free(D);
    }
}
#endif

void tq_scores_mem(const int32_t* codes, int64_t n, int b, int W, int g, const float* lut, const float* norms,
                   const int64_t* rows, int64_t nrows, float* out, int threads, int impl)
{
#if defined(__AVX2__)
    const int std_g = (b == 3) ? 2 : 8 / b;
    if (impl == 1 && b >= 1 && b <= 4 && g == std_g) {
        mem_avx2(codes, n, b, W, lut, norms, rows, nrows, out, threads);
        return;
    }
#endif
    (void)impl;
    mem_portable(codes, n, b, W, g, lut, norms, rows, nrows, out, threads);
}

/* ---------------------------------------------------------------------------------------- the question */
/* qrot = Πq from PiT = Πᵀ (d, d), and the lookup table (d/g, 2^(g·b)): float64 sums (each float32 product is exact in
 * float64), rounded to float32 at the end, one thread. PiT NULL: qrot is given, only the table is built. */
void tq_prepare(const float* q, const float* PiT, int d, const float* cent, int b, int g, float* qrot, float* lut)
{
    if (PiT) {
        double* a = (double*)calloc((size_t)d, sizeof(double));
        for (int j = 0; j < d; j++) {
            const double qj = (double)q[j];
            const float* P = PiT + (int64_t)j * d;
            for (int i = 0; i < d; i++) a[i] += qj * (double)P[i];
        }
        for (int i = 0; i < d; i++) qrot[i] = (float)a[i];
        free(a);
    }
    if (!lut) return;
    const int E = 1 << (g * b), G = d / g;
    double* C = (double*)malloc((size_t)g * E * sizeof(double));      /* C[t][e]: coordinate t's centroid at index e */
    double* a = (double*)malloc((size_t)E * sizeof(double));
    for (int t = 0; t < g; t++)
        for (int e = 0; e < E; e++) {
            int code = 0;
            for (int k = 0; k < b; k++) code |= ((e >> (k * g + t)) & 1) << k;
            C[(int64_t)t * E + e] = (double)cent[code];
        }
    for (int gr = 0; gr < G; gr++) {
        for (int e = 0; e < E; e++) a[e] = 0.0;
        for (int t = 0; t < g; t++) {
            const double qt = (double)qrot[gr * g + t];
            const double* Ct = C + (int64_t)t * E;
            for (int e = 0; e < E; e++) a[e] += qt * Ct[e];
        }
        float* L = lut + (int64_t)gr * E;
        for (int e = 0; e < E; e++) L[e] = (float)a[e];
    }
    free(a);
    free(C);
}

/* ---------------------------------------------------------------------------------------- the re-check */
static float half_to_float(uint16_t h)
{
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, f = h & 1023u;
    union { uint32_t u; float x; } v;
    if (e == 0) {                                                       /* zero or subnormal: f · 2⁻²⁴, exact */
        v.x = (float)f * (1.0f / 16777216.0f);
        v.u |= s;
    } else {
        v.u = s | (e == 31u ? 0x7f800000u : (e + 112u) << 23) | (f << 13);
    }
    return v.x;
}

/* out[i] = ⟨q, x_i⟩ in float64 for the float16 vector x_i of d values at byte at[i] of the open file fds[i]. The same
 * operations in the same order for every i, so equal vectors tie exactly. Returns 0, or 1 + an i that could not be read. */
int64_t tq_rescore(const int32_t* fds, const int64_t* at, int64_t n, int d, const float* q, double* out, int threads)
{
    int64_t bad = 0;
#if defined(_WIN32)
    (void)fds; (void)at; (void)d; (void)q; (void)out; (void)threads;
    return n ? 1 : 0;
#else
    #pragma omp parallel num_threads(threads)
    {
        uint16_t* h = (uint16_t*)malloc((size_t)d * 2);
        float* x = (float*)malloc((size_t)d * sizeof(float));
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            size_t got = 0, want = (size_t)d * 2;
            while (h && x && got < want) {
                const ssize_t r = pread(fds[i], (char*)h + got, want - got, (off_t)(at[i] + (int64_t)got));
                if (r > 0) got += (size_t)r;
                else if (r == 0 || errno != EINTR) break;
            }
            if (got < want) {
                #pragma omp critical
                bad = i + 1;
                continue;
            }
            int j = 0;
#if defined(__F16C__)
            for (; j + 8 <= d; j += 8) _mm256_storeu_ps(x + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(h + j))));
#endif
            for (; j < d; j++) x[j] = half_to_float(h[j]);
            double a[8] = {0};
            for (j = 0; j + 8 <= d; j += 8)
                for (int l = 0; l < 8; l++) a[l] += (double)q[j + l] * (double)x[j + l];
            for (; j < d; j++) a[0] += (double)q[j] * (double)x[j];
            out[i] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
        free(h);
        free(x);
    }
    return bad;
#endif
}

/* impl: 0 portable, 1 AVX2 (the portable one where AVX2 is not compiled in or g is not the standard group size). */
void tq_scores(const int32_t* planes, int64_t n, int64_t stride, int b, int W, int g, const float* lut,
               const float* norms, const int64_t* rows, int64_t nrows, float* out, int threads, int impl)
{
#if defined(__AVX2__)
    const int std_g = (b == 3) ? 2 : 8 / b;
    if (impl == 1 && b >= 1 && b <= 4 && g == std_g) {
        scores_avx2(planes, n, stride, b, W, lut, norms, rows, nrows, out, threads);
        return;
    }
#endif
    (void)impl;
    scores_portable(planes, n, stride, b, W, g, lut, norms, rows, nrows, out, threads);
}
