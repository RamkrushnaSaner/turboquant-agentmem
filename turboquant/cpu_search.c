/* TurboQuant_mse scores on the CPU, straight from bit-plane codes (AgentMem Phase 2 · B2).
 *
 * planes: (b, W, ·) int32 — plane k, word w holds bit k of 32 coordinates, memory index fastest (turboquant/fastsearch.py);
 * `stride` elements between consecutive (plane, word) rows (≥ n: a buffer with spare capacity), n memories in use.
 * Coordinates are taken g at a time (b = 1 → 8, 2 → 4, 3 → 2, 4 → 2); for each group the b planes give a (g·b)-bit
 * index into a per-question lookup table lut[G][E] (G = W·32/g groups, E = 2^(g·b) entries) holding
 * Σ_t (Πq)_t · c[code_t]. Plane-major index: bits [k·g, k·g + g) hold plane k's bits of the group's g coordinates.
 * score = norm · Σ_groups lut[group][index]; all memories (rows == NULL) or a list of rows. OpenMP over blocks.
 *
 * Two implementations give bit-for-bit the same scores (one float32 accumulator per memory, the groups added in the
 * same order): a portable one (impl 0, vectorized by the compiler) and, where the compiler targets AVX2, one with
 * AVX2 gathers that keeps 16 memories' accumulators in registers (impl 1). The loader times both and keeps the faster.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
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
