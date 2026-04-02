/* ============================================================
 * solver_fast.cu — ECDLP Solver v5.0 (per-step affine normalization)
 *
 * Pollard's Rho with:
 *   - Per-step affine normalization (Itoh-Tsujii inversion every step)
 *   - Partition on AFFINE x (critical fix: projective X depends on Z)
 *   - Each thread walks independently (full GPU utilization)
 *   - Frobenius canonicalization of DPs
 *   - uint64 field elements for maximum throughput
 *
 * v5.0 fix: Walk partition p = x.hi & 31 MUST use affine x, not
 *   projective X. Without normalization, two walks reaching the same
 *   affine point with different Z get different p → walks never merge
 *   → Pollard's Rho degenerates to random DP sampling (years, not days).
 *
 * Target: ~1.5-2G iter/s on RTX 5090
 * ============================================================ */

#define AGENT_VERSION "2.3.8"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <signal.h>
#ifdef _WIN32
#include <windows.h>
#include <process.h>   /* _beginthreadex for async DP sender */
#endif
#include <cuda_runtime.h>

#include "ec_fast.cuh"
#include "http_client.h"

/* ── Configuration ── */
#define WALK_R          32       /* partitions for additive walk */
#define DP_BITS_DEFAULT 25       /* distinguished point bits */
#define BLOCK_SIZE      128      /* threads per block (more blocks/SM → higher occupancy) */
#define GRID_SIZE       1360     /* blocks (170 SM × 8 blocks/SM target) */
#define STEPS_PER_LAUNCH 2048   /* iterations per kernel launch (reduced: per-step inversion) */
#define DP_CHECK_INTERVAL 1     /* check DP every step (per-step affine normalization) */
#define MAX_DP_OUTPUT   (1<<18) /* 262144 DP output buffer */
#define CYCLE_LIMIT_MULT 8      /* restart after 8 * 2^dp_bits steps */
#define WARP_SIZE       32

/* ── Walk table entry (affine, precomputed) ── */
typedef struct {
    fe_t   sx, sy;  /* S_p = c_p*G + d_p*Q (affine) */
    sc_t   c, d;    /* coefficients */
} walk_t;

/* Walk table in constant memory: 32 × 64B = 2KB
 * Broadcast to all threads in a warp with zero bank conflicts */
__constant__ walk_t d_walk_const[WALK_R];

/* Frobenius eigenvalue powers: lambda^i mod ORDER for i=0..112
 * lambda satisfies lambda^2 - lambda + 2 = 0 (mod ORDER)
 * sigma^113 = identity => lambda^113 = 1 (mod ORDER)
 * 113 × 16 bytes = 1808 bytes in constant memory */
__constant__ sc_t d_lambda_pow[113];

/* ── Worm state (projective López-Dahab: x = X/Z, y = Y/Z²) ── */
typedef struct {
    fe_t   X, Y, Z; /* projective coords */
    sc_t   a, b;    /* R = a*G + b*Q */
    uint64_t steps;
    uint32_t resets; /* cycle-reset counter (for diverse re-seeding) */
    /* Brent's cycle detection: 32-bit fingerprint avoids full fe_t compare,
     * saves 4 registers vs storing brent_X directly.  False positive rate
     * ~1/2^32 per step → ~0.06 spurious resets per 268M-step lifetime. */
    uint32_t brent_hash;    /* fingerprint of Brent's "tortoise" point    */
    uint32_t brent_lambda;  /* steps since last power-of-2 snapshot       */
    uint32_t brent_power;   /* current power-of-2 threshold (1,2,4,8,...) */
    fe_t     last_dp_x;     /* [FIX] affine x of last emitted DP — filters negation-map self-collisions */
} worm_t; /* 120 bytes — +16 bytes/worm for last_dp_x */

/* ── DP record ── */
typedef struct {
    fe_t  canon_x;
    sc_t  a, b;
    int   frob_idx;
} dp_t;

/* ── Hash table entry ── */
typedef struct {
    fe_t  key;
    sc_t  a, b;
    int   frob_idx;
    int   occupied;
} ht_entry_t;

/* ── López-Dahab mixed addition (madd-2005-dl, a=1): 8M + 5S ──
 *
 * From EFD: https://hyperelliptic.org/EFD/g12o/auto-code/binary/ld/mladd/madd-2005-dl.op3
 * Adapted for a²=a=1 (curve y²+xy = x³+x²+1).
 *
 * Input:  (X1:Y1:Z1) projective LD, (x2,y2) affine
 * Output: (X3:Y3:Z3) projective LD
 *
 * A  = Y1 + y2*Z1²
 * B  = X1 + x2*Z1
 * C  = Z1*B
 * D  = B²*(C + a*Z1²)    [a=1 → D = B²*(C + Z1²) = B²*C + B²*Z1²]
 * Z3 = C²
 * E  = A*C
 * X3 = A² + D + E         [= A² + B²*C + B²*Z1² + A*C]
 *    = A² + E + Z3 + B²*C [since B²*Z1² = (Z1*B)² = C² = Z3]
 * F  = x2*Z3
 * G  = (x2+y2)*Z3²
 * Y3 = (E+Z3)*(X3+F) + G
 */
#ifdef __CUDACC__
__device__ __forceinline__
#else
static inline
#endif
void ld_madd(fe_t X1, fe_t Y1, fe_t Z1,
             fe_t x2, fe_t y2,
             fe_t *X3, fe_t *Y3, fe_t *Z3)
{
    fe_t Z1sq = fe_sqr(Z1);              /* S1: Z1²                     */
    fe_t xZ   = fe_mul(x2, Z1);          /* M1: x2*Z1                   */
    fe_t B    = fe_add(X1, xZ);           /*     X1 + x2*Z1              */
    fe_t yZ2  = fe_mul(y2, Z1sq);         /* M2: y2*Z1²                  */
    fe_t A    = fe_add(Y1, yZ2);          /*     Y1 + y2*Z1²             */

    fe_t C    = fe_mul(Z1, B);            /* M3: Z1*B                    */
    fe_t B2   = fe_sqr(B);               /* S2: B²                      */
    fe_t C2   = fe_sqr(C);               /* S3: C² = Z3                 */
    fe_t E    = fe_mul(A, C);             /* M4: A*C                     */
    fe_t B2C  = fe_mul(B2, C);            /* M5: B²*C                    */
    fe_t A2   = fe_sqr(A);               /* S4: A²                      */

    /* X3 = A² + E + Z3 + B²*C   (D = B²*C + C² = B²*C + Z3) */
    *X3 = fe_add(fe_add(fe_add(A2, E), C2), B2C);
    *Z3 = C2;

    /* Y3 = (E + Z3)*(X3 + x2*Z3) + (x2+y2)*Z3² */
    fe_t EpZ3 = fe_add(E, C2);           /*     E + Z3                  */
    fe_t xZ3  = fe_mul(x2, C2);          /* M6: x2*Z3                   */
    fe_t F    = fe_add(*X3, xZ3);        /*     X3 + x2*Z3              */
    fe_t t1   = fe_mul(EpZ3, F);         /* M7: (E+Z3)*(X3+x2*Z3)      */
    fe_t Z3sq = fe_sqr(C2);              /* S5: Z3²                     */
    fe_t G    = fe_mul(fe_add(x2, y2),   /* M8: (x2+y2)*Z3²             */
                       Z3sq);
    *Y3 = fe_add(t1, G);
}

/* Cost: 8M + 5S (correct madd-2005-dl for a=1) */

/* ── Specialized ld_madd for Z1=1 (affine input) ──
 *
 * When Z1=1: Z1²=1, x2*Z1=x2, y2*Z1²=y2, Z1*B=B, C²=B²
 * Saves 3M + 2S vs general case → 5M + 3S total.
 *
 * Used after per-step normalization (wZ is always FE_ONE).
 */
#ifdef __CUDACC__
__device__ __forceinline__
#else
static inline
#endif
void ld_madd_z1(fe_t x1, fe_t y1,       /* affine input (Z=1) */
                fe_t x2, fe_t y2,        /* affine walk table point */
                fe_t *X3, fe_t *Y3, fe_t *Z3)
{
    fe_t B    = fe_add(x1, x2);           /* x1 + x2 (Z1=1 → X1=x1)     */
    fe_t A    = fe_add(y1, y2);           /* y1 + y2 (Z1²=1 → Y1=y1)     */
    fe_t B2   = fe_sqr(B);               /* S1: B²                       */
    fe_t E    = fe_mul(A, B);            /* M1: A*B  (C=B when Z1=1)     */
    fe_t B3   = fe_mul(B2, B);           /* M2: B²*B = B³                */
    fe_t A2   = fe_sqr(A);              /* S2: A²                       */

    /* X3 = A² + A*B + B² + B³ */
    *X3 = fe_add(fe_add(fe_add(A2, E), B2), B3);
    *Z3 = B2;                            /* Z3 = B² (= C² when Z1=1)    */

    /* Y3 = (E + B²)*(X3 + x2*B²) + (x2+y2)*B⁴ */
    fe_t EpZ3 = fe_add(E, B2);
    fe_t xZ3  = fe_mul(x2, B2);         /* M3: x2*Z3                    */
    fe_t F    = fe_add(*X3, xZ3);
    fe_t t1   = fe_mul(EpZ3, F);        /* M4: (E+Z3)*(X3+x2*Z3)       */
    fe_t B4   = fe_sqr(B2);             /* S3: B⁴ = Z3²                */
    fe_t G    = fe_mul(fe_add(x2, y2),  /* M5: (x2+y2)*Z3²              */
                       B4);
    *Y3 = fe_add(t1, G);
}
/* Cost: 5M + 3S (saves 3M + 2S over general ld_madd when Z1=1) */

/* ── Device hash: splitmix64 (excellent bit mixing, 2 muls) ── */
__device__ static uint64_t device_hash64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* ── CUDA kernel: Pollard's Rho with per-step affine normalization ──
 *
 * v5.0: Each thread walks in AFFINE coordinates (Z=1 always).
 * Per-step Itoh-Tsujii inversion ensures partition function uses
 * affine x → walks that reach same point WILL merge (deterministic).
 * DP check is free (already have affine x, just a bitmask test).
 *
 * Per-step cost: ld_madd_z1 (5M+3S) + Itoh-Tsujii (8M+116S) + normalize (2M+1S)
 *              = 15M + 120S total (~3× slower per step, but algorithm WORKS)
 *
 * Optimizations:
 *   - __launch_bounds__(128, 8): target 8 blocks/SM for higher occupancy
 *   - Walk table in shared memory: avoids constant cache serialization
 *   - ld_madd_z1: saves 3M+2S vs general ld_madd (Z=1 always)
 */
__global__ void pollard_kernel(
    worm_t       *worms,
    dp_t         *dp_output,
    uint32_t     *dp_count,
    uint32_t     *reset_count,
    uint32_t      dp_mask,
    int           steps_per_launch,
    uint64_t      cycle_limit,
    int           max_dp,
    uint64_t      rng_seed,
    int           dp_check_interval)
{
    /* Load walk table from constant to shared memory (2KB, broadcast) */
    __shared__ walk_t s_walk[WALK_R];
    if (threadIdx.x < WALK_R)
        s_walk[threadIdx.x] = d_walk_const[threadIdx.x];
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    /* Load worm state into registers */
    worm_t w = worms[tid];
    fe_t wX = w.X, wY = w.Y, wZ = w.Z;
    sc_t wa = w.a, wb = w.b;
    uint64_t wsteps = w.steps;
    uint32_t wresets = w.resets;
    uint32_t w_brent_hash = w.brent_hash;
    uint32_t w_brent_lambda = w.brent_lambda;
    uint32_t w_brent_power = w.brent_power;
    fe_t w_last_dp_x = w.last_dp_x;  /* [FIX] negation-map self-collision filter */
    int w_is_inf = fe_is_zero(wZ);

    /* Fruitless 2-cycle detection state (local registers, not persisted) */
    fe_t prev1_X = FE_ZERO;
    fe_t prev2_X = FE_ZERO;

    for (int step = 0; step < steps_per_launch; step++) {
        int force_reset = 0;

        /* ── Walk step with canonical lifting + per-step affine normalization ──
         *
         * v7.0 FROBENIUS-INVARIANT WALK:
         * 1. Canonicalize current point: find σ^i(P) with lex-min x
         * 2. Lift to canonical representative: apply σ^i to (x,y)
         * 3. Scale coefficients: (a,b) *= λ^i
         * 4. Compute partition from CANONICAL x → same for all orbit members
         * 5. Walk step: add walk table entry from canonical point
         * 6. Normalize to affine (Itoh-Tsujii inversion)
         *
         * This ensures walks through P, τ^i(P), and -P take identical steps,
         * reducing effective search space from ORDER to ORDER/226.
         * (Frobenius orbit = 113, negation = ×2, since λ^113 ≡ 1 mod ORDER.)
         * Cost: +112 sqr (canon) + ~ci sqr×2 (lift) + 2 sc_mul128 + 1 cmp per step.
         */
        if (!w_is_inf) {
            /* ── Step 1-3: Canonical lifting ── */
            canon_t can = ec_canon_x(wX);
            int ci = can.frob_idx;
#ifdef VERIFY_SC_MUL
            sc_t wa_before_canon = wa, wb_before_canon = wb;
#endif

            if (ci != 0) {
                /* Apply σ^ci: (x,y) → (x^(2^ci), y^(2^ci)) */
                wX = can.canon_x;  /* OPT-1: already computed by ec_canon_x */
                wY = fe_sqr_k(wY, ci);
                /* Scale coefficients by λ^ci: P_real = λ^(-ci) * P_canon */
                wa = sc_mul128(wa, d_lambda_pow[ci]);
                wb = sc_mul128(wb, d_lambda_pow[ci]);
#ifdef VERIFY_SC_MUL
                /* Debug: compare hw vs ref for first 100 steps per thread 0 */
                if (tid == 0 && step < 100) {
                    sc_t ref_a = sc_mul128_ref(wa_before_canon, d_lambda_pow[ci]);
                    sc_t ref_b = sc_mul128_ref(wb_before_canon, d_lambda_pow[ci]);
                    if (ref_a.lo != wa.lo || ref_a.hi != wa.hi ||
                        ref_b.lo != wb.lo || ref_b.hi != wb.hi) {
                        printf("SC_MUL MISMATCH step=%d ci=%d\n", (int)step, ci);
                    }
                }
#endif
            }

            /* ── Step 3b: Negation canonicalization ──
             * -(x,y) = (x, x⊕y) on binary Koblitz.  Pick y = min(y, x⊕y).
             * If negated: (a,b) → (-a,-b) mod ORDER, since -(aG+bQ) = (-a)G+(-b)Q.
             * Combined with Frobenius: walk is invariant under full 226-element orbit. */
            fe_t neg_y = fe_add(wX, wY);
            if (fe_cmp(neg_y, wY) < 0) {
                wY = neg_y;
                wa = sc_neg(wa);
                wb = sc_neg(wb);
            }

            /* ── Step 4: Partition index from canonical x ── */
            int p = (int)(wX.hi & (WALK_R - 1));

            /* ── Step 4b: Fruitless 2-cycle escape ──
             * Negation map causes cycles: P → P+S[p] → canon=-Q → -Q+S[p] → P.
             * Probability ~1/(2*WALK_R) per step → all worms trapped within minutes.
             * Fix: if canonical x matches either of the two previous values,
             * deterministically shift partition index. Two worms in the same
             * trap break out identically → Pollard's Rho collision property preserved.
             * Cost: 4 registers (prev1_X, prev2_X), 2 comparisons per step. */
            if (fe_equal(wX, prev1_X) || fe_equal(wX, prev2_X)) {
                p = (p + 1) & (WALK_R - 1);
            }
            prev2_X = prev1_X;
            prev1_X = wX;

            /* ── Step 5: Walk step from canonical representative ── */

            fe_t nX, nY, nZ;
            ld_madd_z1(wX, wY,
                       s_walk[p].sx, s_walk[p].sy,
                       &nX, &nY, &nZ);

            if (fe_is_zero(nZ)) {
                /* Point at infinity → reset with 64-bit subset-sum */
                wresets++;
                atomicAdd(reset_count, 1);
                uint64_t seed = device_hash64(
                    rng_seed + (uint64_t)tid * 0x9E3779B97F4A7C15ULL
                             + (uint64_t)wresets * 0x517CC1B727220A95ULL);
                if (seed == 0) seed = 1;
                ecpt_t R = ecpt_inf();
                sc_t ra = sc_zero(), rb = sc_zero();
                /* 2-bit coefficients (0..3) per entry: 4^32 = 2^64 combinations */
                for (int i = 0; i < WALK_R; i++) {
                    uint32_t c = (uint32_t)((seed >> (i * 2)) & 3);
                    for (uint32_t j = 0; j < c; j++) {
                        R = ec_add_full(R, ecpt_make(s_walk[i].sx, s_walk[i].sy, 0));
                        ra = sc_add(ra, s_walk[i].c);
                        rb = sc_add(rb, s_walk[i].d);
                    }
                }
                wX = R.x; wY = R.y; wZ = FE_ONE;
                w_is_inf = R.is_inf;
                wa = ra; wb = rb;
                wsteps = 0;
                w_brent_hash = (uint32_t)wX.lo ^ (uint32_t)(wX.hi >> 7);
                w_brent_lambda = 0;
                w_brent_power = 1;
                w_last_dp_x = FE_ZERO;  /* [FIX] reset DP memory on worm reset */
                continue;
            }

            /* ── Step 6: Per-step affine normalization (Itoh-Tsujii) ── */
            fe_t z_inv = fe_inv(nZ);
            wX = fe_mul(nX, z_inv);            /* x = X / Z       */
            fe_t z_inv2 = fe_sqr(z_inv);
            wY = fe_mul(nY, z_inv2);           /* y = Y / Z²      */
            wZ = FE_ONE;

            wa = sc_add(wa, s_walk[p].c);
            wb = sc_add(wb, s_walk[p].d);

            /* ── DP check (on affine x after walk step) ── */
            if (((wX.lo >> 1) & dp_mask) == 0) {
                /* [FIX-1 WhoCares] Filter same-worm negation 2-cycle: skip if
                 * this DP has the same affine x as the last DP from this worm. */
                if (!fe_equal(wX, w_last_dp_x)) {
                    w_last_dp_x = wX;
                    uint32_t idx = atomicAdd(dp_count, 1);
                    if (idx < (uint32_t)max_dp) {
                        /* [FIX-2 Angel] Full canonicalization of DP coefficients.
                         * The walk step output P_new = wa*G + wb*Q is NOT negation-
                         * canonical. Two worms producing P and -P would store
                         * (a,b) and (-a,-b) with the same canon_x → trivial collision.
                         *
                         * Fix: apply Frobenius + negation canonicalization to the
                         * coefficients at DP storage time. This makes P and -P
                         * produce the SAME (a,b) → seen as duplicate, not collision.
                         * Genuine collisions (independent walks) produce different
                         * (a,b) ratios and remain resolvable.
                         *
                         * After this, frob_idx is always 0 (fully canonical). */
                        canon_t dp_can = ec_canon_x(wX);
                        sc_t dp_a = wa, dp_b = wb;

                        /* Step A: Frobenius scaling of coefficients */
                        if (dp_can.frob_idx != 0) {
                            dp_a = sc_mul128(dp_a, d_lambda_pow[dp_can.frob_idx]);
                            dp_b = sc_mul128(dp_b, d_lambda_pow[dp_can.frob_idx]);
                        }

                        /* Step B: Negation canonicalization of coefficients.
                         * Compute y at the canonical Frobenius position,
                         * then apply the same min(y, x+y) test as the walk. */
                        fe_t can_y = (dp_can.frob_idx == 0) ? wY
                                   : fe_sqr_k(wY, dp_can.frob_idx);
                        fe_t can_neg_y = fe_add(dp_can.canon_x, can_y);
                        if (fe_cmp(can_neg_y, can_y) < 0) {
                            dp_a = sc_neg(dp_a);
                            dp_b = sc_neg(dp_b);
                        }

                        dp_output[idx].canon_x = dp_can.canon_x;
                        dp_output[idx].a = dp_a;
                        dp_output[idx].b = dp_b;
                        dp_output[idx].frob_idx = 0;  /* fully canonicalized */
                    }
                }
            }

            /* ── Brent's cycle detection (32-bit fingerprint) ──
             * Detects cycles of ANY length in O(cycle_length) steps.
             * Without this, a worm trapped in a short DP-less cycle
             * (e.g. length 100) produces ZERO DPs for up to 21 hours
             * (cycle_limit / per-thread speed). With Brent, the cycle
             * is detected in ~200 steps (~0.06s) and the worm is reset.
             * Cost: 1 XOR + 1 compare + 1 branch per step, +3 registers. */
            {
                uint32_t brent_fp = (uint32_t)wX.lo ^ (uint32_t)(wX.hi >> 7);
                if (brent_fp == w_brent_hash) {
                    force_reset = 1;
                } else {
                    w_brent_lambda++;
                    if (w_brent_lambda >= w_brent_power) {
                        w_brent_hash = brent_fp;
                        w_brent_power <<= 1;
                        w_brent_lambda = 0;
                    }
                }
            }
        }
        wsteps++;

        /* ── Cycle reset: Brent-detected cycle OR cycle_limit safety net ──
         * 64-bit subset-sum: 2-bit coefficients (0..3) per walk entry
         * gives 4^32 = 2^64 unique starting points (was 2^32). */
        if (force_reset || wsteps > cycle_limit) {
            wresets++;
            atomicAdd(reset_count, 1);
            uint64_t seed = device_hash64(
                rng_seed + (uint64_t)tid * 0x9E3779B97F4A7C15ULL
                         + (uint64_t)wresets * 0x517CC1B727220A95ULL);
            if (seed == 0) seed = 1;
            ecpt_t R = ecpt_inf();
            sc_t ra = sc_zero(), rb = sc_zero();
            for (int i = 0; i < WALK_R; i++) {
                uint32_t c = (uint32_t)((seed >> (i * 2)) & 3);
                for (uint32_t j = 0; j < c; j++) {
                    R = ec_add_full(R, ecpt_make(s_walk[i].sx, s_walk[i].sy, 0));
                    ra = sc_add(ra, s_walk[i].c);
                    rb = sc_add(rb, s_walk[i].d);
                }
            }
            wX = R.x; wY = R.y; wZ = FE_ONE;
            w_is_inf = R.is_inf;
            wa = ra; wb = rb;
            wsteps = 0;
            w_brent_hash = (uint32_t)wX.lo ^ (uint32_t)(wX.hi >> 7);
            w_brent_lambda = 0;
            w_brent_power = 1;
            w_last_dp_x = FE_ZERO;  /* [FIX] reset DP memory on worm reset */
            force_reset = 0;
        }
    }

    /* Write back worm state */
    worms[tid].X = wX;
    worms[tid].Y = wY;
    worms[tid].Z = wZ;
    worms[tid].a = wa;
    worms[tid].b = wb;
    worms[tid].steps = wsteps;
    worms[tid].resets = wresets;
    worms[tid].brent_hash = w_brent_hash;
    worms[tid].brent_lambda = w_brent_lambda;
    worms[tid].brent_power = w_brent_power;
    worms[tid].last_dp_x = w_last_dp_x;  /* [FIX] persist DP memory across launches */
}

/* ── HOST CODE ── */

/* Hash table */
typedef struct {
    ht_entry_t *entries;
    uint64_t    capacity;
    uint64_t    count;
} htable_t;

static uint64_t ht_hash(const fe_t *key, uint64_t cap) {
    uint64_t h = 14695981039346656037ULL;
    h ^= key->lo; h *= 1099511628211ULL;
    h ^= key->hi; h *= 1099511628211ULL;
    return h & (cap - 1);
}

static int ht_init(htable_t *ht, int bits) {
    ht->capacity = 1ULL << bits;
    ht->count = 0;
    size_t sz = (size_t)ht->capacity * sizeof(ht_entry_t);
    ht->entries = (ht_entry_t *)calloc(1, sz);
    if (!ht->entries) {
        fprintf(stderr, "HT alloc failed (%.1f GB)\n", sz / 1e9);
        return -1;
    }
    printf("Hash table: %llu entries (%.1f MB)\n",
           (unsigned long long)ht->capacity, sz / (1024.0*1024.0));
    return 0;
}

static int ht_insert(htable_t *ht, const dp_t *dp, ht_entry_t *match) {
    if ((double)ht->count / ht->capacity > 0.7) return -1;

    uint64_t idx = ht_hash(&dp->canon_x, ht->capacity);
    for (uint64_t i = 0; i < ht->capacity; i++) {
        uint64_t slot = (idx + i) & (ht->capacity - 1);
        ht_entry_t *e = &ht->entries[slot];

        if (!e->occupied) {
            e->key = dp->canon_x;
            e->a = dp->a;
            e->b = dp->b;
            e->frob_idx = dp->frob_idx;
            e->occupied = 1;
            ht->count++;
            return 0;
        }

        if (fe_equal(e->key, dp->canon_x)) {
            if (e->a.lo != dp->a.lo || e->a.hi != dp->a.hi ||
                e->b.lo != dp->b.lo || e->b.hi != dp->b.hi) {
                *match = *e;
                return 1; /* COLLISION */
            }
            return 0; /* duplicate */
        }
    }
    return -1;
}

static int try_solve(const dp_t *dp1, const ht_entry_t *dp2,
                     ecpt_t G, ecpt_t Q, sc_t *solution) {
    sc_t da = sc_sub(dp1->a, dp2->a);
    sc_t db = sc_sub(dp2->b, dp1->b);
    if (sc_is_zero(db)) return 0;

    sc_t db_inv = sc_inv(db);
    sc_t k = sc_mul128(da, db_inv);

    ecpt_t Qcheck = ec_mul(k, G);
    if (!Qcheck.is_inf && fe_equal(Qcheck.x, Q.x) && fe_equal(Qcheck.y, Q.y)) {
        *solution = k;
        return 1;
    }

    sc_t neg_k = sc_sub(sc_make(SC_ORDER_LO, SC_ORDER_HI), k);
    Qcheck = ec_mul(neg_k, G);
    if (!Qcheck.is_inf && fe_equal(Qcheck.x, Q.x) && fe_equal(Qcheck.y, Q.y)) {
        *solution = neg_k;
        return 1;
    }

    return 0;
}

/* ── Frobenius lambda power table init ──
 * Precomputed: lambda^i mod ORDER for i=0..112
 * lambda = 0x0000009A274F32BCDFC622AEBB915B9DDA
 * Verified: lambda^2 - lambda + 2 = 0 (mod ORDER), lambda^113 = 1 */
static void init_lambda_table(sc_t *table) {
    table[  0] = sc_make(0x0000000000000001ULL, 0x000000000000ULL);
    table[  1] = sc_make(0xC622AEBB915B9DDAULL, 0x9A274F32BCDFULL);
    table[  2] = sc_make(0xC622AEBB915B9DD8ULL, 0x9A274F32BCDFULL);
    table[  3] = sc_make(0x39DB10D61E124C97ULL, 0x65D8B0CD4320ULL);
    table[  4] = sc_make(0xAD9372F0AAC8FB5AULL, 0x318A1267C960ULL);
    table[  5] = sc_make(0x39DB10D61E124C9FULL, 0x65D8B0CD4320ULL);
    table[  6] = sc_make(0xDEB42AF4C88055EBULL, 0x02C48BFDB05EULL);
    table[  7] = sc_make(0x6AFBC8DA3BC9A720ULL, 0x37132A632A1EULL);
    table[  8] = sc_make(0xAD9372F0AAC8FB4AULL, 0x318A1267C960ULL);
    table[  9] = sc_make(0xD799A0CDE2A3977DULL, 0xC363BDA17523ULL);
    table[ 10] = sc_make(0x7C72BAEC8D11A0E9ULL, 0x604F98D1E262ULL);
    table[ 11] = sc_make(0xCD3AF87426A646D5ULL, 0xD9881D8EF81AULL);
    table[ 12] = sc_make(0xD455829B0C830503ULL, 0x18E8EBEB3355ULL);
    table[ 13] = sc_make(0x39DB10D61E124C3FULL, 0x65D8B0CD4320ULL);
    table[ 14] = sc_make(0x91300BA0050C4239ULL, 0x3406D8F6DC74ULL);
    table[ 15] = sc_make(0x1D77A9857855942EULL, 0x6855775C5634ULL);
    table[ 16] = sc_make(0xFB1792456E3D0FBCULL, 0x0047C56E9D4AULL);
    table[ 17] = sc_make(0xC025FECC2CFFD1D3ULL, 0x2F9CD6B5F0E2ULL);
    table[ 18] = sc_make(0xC9F6DA415085B25BULL, 0x2F0D4BD8B64CULL);
    table[ 19] = sc_make(0x49A89C3AA5F3F928ULL, 0xCFD39E6CD487ULL);
    table[ 20] = sc_make(0xB5BAE7B804E89472ULL, 0x71B906BB67EDULL);
    table[ 21] = sc_make(0x22652E6617DC7708ULL, 0xD211C9E1BEDFULL);
    table[ 22] = sc_make(0xB6ED1E87BD793897ULL, 0xEE9FBC6AEF03ULL);
    table[ 23] = sc_make(0x7220814D3D2E34FAULL, 0x4A7C28A77145ULL);
    table[ 24] = sc_make(0x0441C361211798B2ULL, 0x6D3CAFD1933EULL);
    table[ 25] = sc_make(0x1FFE805856291931ULL, 0xD8445E82B0B3ULL);
    table[ 26] = sc_make(0x1778B927C367D240ULL, 0xFDCAFEDF8A37ULL);
    table[ 27] = sc_make(0xD7797808C6838A51ULL, 0x4D4241DA28D0ULL);
    table[ 28] = sc_make(0xA88384DC9E8FBAB7ULL, 0x51AC441B1462ULL);
    table[ 29] = sc_make(0xF98E545CC0F69088ULL, 0xB727C066C2C0ULL);
    table[ 30] = sc_make(0xA8874AA383D71B1AULL, 0x13CF383099FBULL);
    table[ 31] = sc_make(0xB566210D60C5CEF0ULL, 0xA57FB7631479ULL);
    table[ 32] = sc_make(0x64578BC6591798BCULL, 0x7DE14701E082ULL);
    table[ 33] = sc_make(0xF989093D46F9E54FULL, 0x32E1D83BB78EULL);
    table[ 34] = sc_make(0x30D7B14244389E4AULL, 0x371F4A37F68AULL);
    table[ 35] = sc_make(0x3DC35E5965B2BE1FULL, 0xD15B99C0876CULL);
    table[ 36] = sc_make(0xDC13FBD4DD41818BULL, 0x631D05509A57ULL);
    table[ 37] = sc_make(0x6088BE4570B7DA33ULL, 0xC065D1CF8B7FULL);
    table[ 38] = sc_make(0xA85E862D65A2C190ULL, 0xFA2BC72E56CFULL);
    table[ 39] = sc_make(0xE74AC93433A0F79DULL, 0x7960238F3FD0ULL);
    table[ 40] = sc_make(0x96893BFCC7374963ULL, 0x850895329231ULL);
    table[ 41] = sc_make(0xC7F169260F63449CULL, 0x92484E14128FULL);
    table[ 42] = sc_make(0x9ADCB0BE30629C49ULL, 0x883723AEEE2CULL);
    table[ 43] = sc_make(0x0AF79E03C109FD84ULL, 0x63A68786C90DULL);
    table[ 44] = sc_make(0xD53BFC190FB2AF65ULL, 0x53384028ECB3ULL);
    table[ 45] = sc_make(0xBF4A7FA33D0C9ED0ULL, 0x8BEB311B5A99ULL);
    table[ 46] = sc_make(0x14D04702CD152A79ULL, 0xE57AB0C98132ULL);
    table[ 47] = sc_make(0x9639074E0269D74CULL, 0xCDA44E92CBFEULL);
    table[ 48] = sc_make(0x6C9638DA17AD6CCDULL, 0x02AEECFFC99AULL);
    table[ 49] = sc_make(0x401FA96171B5931BULL, 0x67664FDA319DULL);
    table[ 50] = sc_make(0x66F337AD425AB981ULL, 0x620875DA9E68ULL);
    table[ 51] = sc_make(0xE6B1A47C0E5D7DBEULL, 0x933BD6263B2DULL);
    table[ 52] = sc_make(0x18C8F4B33915F52FULL, 0xCF2AEA70FE5DULL);
    table[ 53] = sc_make(0x4B636B4CCBC8E426ULL, 0xA8B33E248801ULL);
    table[ 54] = sc_make(0x19CF4178090AE43BULL, 0x0A5D69428B47ULL);
    table[ 55] = sc_make(0x8303EA01D054F0D5ULL, 0xB8F6ECF97B44ULL);
    table[ 56] = sc_make(0x4F656711BE3F285FULL, 0xA43C1A7464B6ULL);
    table[ 57] = sc_make(0x495B529FCD033128ULL, 0x324E40816E2DULL);
    table[ 58] = sc_make(0xAA8C039FAF60B550ULL, 0xE9D60B98A4C0ULL);
    table[ 59] = sc_make(0x17D55E60155A5300ULL, 0x85398A95C866ULL);
    table[ 60] = sc_make(0xC2B8D6441574BD46ULL, 0xB18D73647EE4ULL);
    table[ 61] = sc_make(0x930BD9159A2E01B9ULL, 0xA71A5E38EE18ULL);
    table[ 62] = sc_make(0x0D97EC1F1EB271A0ULL, 0x43FF776FF04FULL);
    table[ 63] = sc_make(0xE77BB91749324314ULL, 0xF5CABAFE141DULL);
    table[ 64] = sc_make(0xCC4BE0D90BCD5FD4ULL, 0x6DCBCC1E337FULL);
    table[ 65] = sc_make(0xFD4FEDCDD844AE92ULL, 0x823656220B43ULL);
    table[ 66] = sc_make(0x64B5EBAD7017D95DULL, 0xA69EBDE5A444ULL);
    table[ 67] = sc_make(0x6A13CFA36EFC66ACULL, 0xA23211A18DBCULL);
    table[ 68] = sc_make(0xA0A5B7DA3E3A9E65ULL, 0x54F495D64533ULL);
    table[ 69] = sc_make(0xCC7BD8250FAFBB80ULL, 0x1090729329BAULL);
    table[ 70] = sc_make(0x8B2E280242A86929ULL, 0x66A746E69F53ULL);
    table[ 71] = sc_make(0xF23677B82348F229ULL, 0x458661C04BDDULL);
    table[ 72] = sc_make(0xDBD7E7454D660A4AULL, 0x7837D3F30D36ULL);
    table[ 73] = sc_make(0xF768B766B642106BULL, 0xED2B1072757AULL);
    table[ 74] = sc_make(0x3FB6A86DCAE3E64AULL, 0xFCBB688C5B0DULL);
    table[ 75] = sc_make(0x50E2F9320DCDAFE7ULL, 0x226547A77017ULL);
    table[ 76] = sc_make(0xD1712779D6E1B839ULL, 0x28EE768EB9FCULL);
    table[ 77] = sc_make(0x2FA8F4A76AB442DEULL, 0xE423E73FD9CEULL);
    table[ 78] = sc_make(0x8CC6A5B3BCF0D26CULL, 0x9246FA2265D4ULL);
    table[ 79] = sc_make(0x2D703B8846642196ULL, 0xC9FF2BA2B238ULL);
    table[ 80] = sc_make(0x13E0AFB27BF06731ULL, 0xA571375DE68FULL);
    table[ 81] = sc_make(0xB8FDF8339E960E78ULL, 0x1172E018821EULL);
    table[ 82] = sc_make(0x913817F2059114FCULL, 0xC690715CB500ULL);
    table[ 83] = sc_make(0x1F3C278AC864F80CULL, 0xA3AAB12BB0C3ULL);
    table[ 84] = sc_make(0xFCC9B7386CB0B887ULL, 0x1689CE7246C1ULL);
    table[ 85] = sc_make(0xBE4CE7463AC29D55ULL, 0xCF346C1AE53BULL);
    table[ 86] = sc_make(0xC4B978D561612C47ULL, 0xA220CF3657B7ULL);
    table[ 87] = sc_make(0x481D69DA9B49DC10ULL, 0x03B7F7008D40ULL);
    table[ 88] = sc_make(0xBEA5F75337635868ULL, 0xBF765893DDD0ULL);
    table[ 89] = sc_make(0x2E6B239E00CFA048ULL, 0xB8066A92C350ULL);
    table[ 90] = sc_make(0xB11CF4894176D9EBULL, 0x3919B96B07AEULL);
    table[ 91] = sc_make(0x54422C709EB36E41ULL, 0xC90CE445810EULL);
    table[ 92] = sc_make(0xF208435E1BC5BA6BULL, 0x56D9716F71B0ULL);
    table[ 93] = sc_make(0x497F69A03D3AB2CFULL, 0xC4BFA8E46F94ULL);
    table[ 94] = sc_make(0x656EE2E405AF3DF9ULL, 0x170CC6058C32ULL);
    table[ 95] = sc_make(0xD26B8EC6EA15AD41ULL, 0x8D8D743CAD09ULL);
    table[ 96] = sc_make(0x078DC8FEDEB7314FULL, 0x5F73E83194A5ULL);
    table[ 97] = sc_make(0x62B46B02B9F9C140ULL, 0x4458FFB83A91ULL);
    table[ 98] = sc_make(0x53969896ABF94915ULL, 0x85712F551147ULL);
    table[ 99] = sc_make(0x8E2B8222E773B108ULL, 0xFCBF2FE49C24ULL);
    table[100] = sc_make(0xE6FC10873EEF0951ULL, 0xF1DCD13A7995ULL);
    table[101] = sc_make(0xCAA08B64CEE37C27ULL, 0xF85E7171414CULL);
    table[102] = sc_make(0xFCA629E8007353F8ULL, 0x14A4CEFC4E20ULL);
    table[103] = sc_make(0x67609241C1883090ULL, 0x23E7EC19CB87ULL);
    table[104] = sc_make(0x6E11FE03700F7313ULL, 0xFA9E4E212F45ULL);
    table[105] = sc_make(0x9F50D97FECFF11F3ULL, 0xB2CE75ED9836ULL);
    table[106] = sc_make(0xC3285C9C6BBC00B3ULL, 0xBD91D9AB39ABULL);
    table[107] = sc_make(0x8484692E412BC740ULL, 0x57F4EDD0093EULL);
    table[108] = sc_make(0xFE2F2F18C88F9AC0ULL, 0xDCD13A7995E6ULL);
    table[109] = sc_make(0xF5265CBC46380C40ULL, 0x2CE75ED98369ULL);
    table[110] = sc_make(0xF8C37DAE13F4ABA6ULL, 0x7344E9E6579BULL);
    table[111] = sc_make(0x0E76C43587849326ULL, 0x19762C3350C8ULL);
    table[112] = sc_make(0x1CED886B0F09264DULL, 0x32EC5866A190ULL);
}

/* ── Walk table init ── */
static void init_walk_table(walk_t *table, int r, ecpt_t G, ecpt_t Q) {
    srand((unsigned)time(NULL));
    printf("Generating walk table (%d entries)...\n", r);
    for (int i = 0; i < r; i++) {
        table[i].c.lo = ((uint64_t)rand() << 32) | rand();
        table[i].c.hi = (uint64_t)rand() & SC_ORDER_HI;
        table[i].d.lo = ((uint64_t)rand() << 32) | rand();
        table[i].d.hi = (uint64_t)rand() & SC_ORDER_HI;
        if (sc_is_zero(table[i].c)) table[i].c.lo = i + 1;
        if (sc_is_zero(table[i].d)) table[i].d.lo = i + 1;

        ecpt_t cG = ec_mul(table[i].c, G);
        ecpt_t dQ = ec_mul(table[i].d, Q);
        ecpt_t S = ec_add_full(cG, dQ);
        table[i].sx = S.x;
        table[i].sy = S.y;
        printf("  S[%2d] on curve: %s\n", i, ec_on_curve(S) ? "yes" : "NO!");
    }
}

/* ── Worm init: subset-sum precomputation for maximum diversity ──
 *
 * Split 32 walk table entries into two halves (A: 0-15, B: 16-31).
 * Precompute all 2^16 = 65536 subset sums for each half
 * (one ec_add_full per sum, using Gray-like enumeration).
 * Then combine halves: worm[i] = sumA[maskA] + sumB[maskB]
 * where maskA, maskB come from a hash of thread ID.
 * Gives up to 2^32 unique starting points.
 */
static uint32_t worm_hash(uint32_t x) {
    /* Murmur-like finalizer for good bit mixing */
    x ^= x >> 16;
    x *= 0x45d9f3bU;
    x ^= x >> 16;
    x *= 0x45d9f3bU;
    x ^= x >> 16;
    return x;
}

/* Full init: precompute subset sums + init all worms */
static void init_worms(worm_t *worms, int n, const walk_t *wt, int r, uint64_t session_seed) {
    int half = r / 2;
    int n_combos = 1 << half;

    printf("Precomputing %d subset sums per half...\n", n_combos);

    ecpt_t *sumA   = (ecpt_t*)malloc(n_combos * sizeof(ecpt_t));
    sc_t   *sumA_a = (sc_t*)malloc(n_combos * sizeof(sc_t));
    sc_t   *sumA_b = (sc_t*)malloc(n_combos * sizeof(sc_t));
    ecpt_t *sumB   = (ecpt_t*)malloc(n_combos * sizeof(ecpt_t));
    sc_t   *sumB_a = (sc_t*)malloc(n_combos * sizeof(sc_t));
    sc_t   *sumB_b = (sc_t*)malloc(n_combos * sizeof(sc_t));

    sumA[0] = ecpt_inf(); sumA_a[0] = sc_zero(); sumA_b[0] = sc_zero();
    sumB[0] = ecpt_inf(); sumB_a[0] = sc_zero(); sumB_b[0] = sc_zero();

    for (int mask = 1; mask < n_combos; mask++) {
        int j = 0;
        { unsigned tmp = (unsigned)mask; while (!(tmp & 1)) { j++; tmp >>= 1; } }
        int prev = mask ^ (1 << j);

        sumA[mask] = ec_add_full(sumA[prev], ecpt_make(wt[j].sx, wt[j].sy, 0));
        sumA_a[mask] = sc_add(sumA_a[prev], wt[j].c);
        sumA_b[mask] = sc_add(sumA_b[prev], wt[j].d);

        sumB[mask] = ec_add_full(sumB[prev], ecpt_make(wt[j + half].sx, wt[j + half].sy, 0));
        sumB_a[mask] = sc_add(sumB_a[prev], wt[j + half].c);
        sumB_b[mask] = sc_add(sumB_b[prev], wt[j + half].d);

        if ((mask & 0xFFF) == 0)
            printf("  precomputing... %d/%d\r", mask, n_combos);
    }
    printf("  Precomputation done: 2 x %d subset sums\n", n_combos);

    printf("Initializing %d worms with unique starting points...\n", n);
    uint32_t h_salt = worm_hash(worm_hash((uint32_t)(session_seed)) + (uint32_t)(session_seed >> 32));
    printf("  session_seed=0x%016llX  h_salt=0x%08X\n",
           (unsigned long long)session_seed, h_salt);

    for (int i = 0; i < n; i++) {
        uint32_t h = worm_hash((uint32_t)i + h_salt);
        int maskA = h & (n_combos - 1);
        int maskB = (h >> half) & (n_combos - 1);
        if (maskA == 0 && maskB == 0) maskA = 1;

        ecpt_t R = ec_add_full(sumA[maskA], sumB[maskB]);
        worms[i].X = R.x;
        worms[i].Y = R.y;
        worms[i].Z = FE_ONE;
        worms[i].a = sc_add(sumA_a[maskA], sumB_a[maskB]);
        worms[i].b = sc_add(sumA_b[maskA], sumB_b[maskB]);
        worms[i].steps = 0;
        worms[i].resets = 0;
        worms[i].brent_hash = (uint32_t)R.x.lo ^ (uint32_t)(R.x.hi >> 7);
        worms[i].brent_lambda = 0;
        worms[i].brent_power = 1;
        worms[i].last_dp_x = FE_ZERO;  /* [FIX] no previous DP yet */

        if (i < 5)
            printf("  worm[%d]: h=0x%08X maskA=%d maskB=%d x=%016llX%016llX\n",
                   i, h, maskA, maskB,
                   (unsigned long long)R.x.hi, (unsigned long long)R.x.lo);
    }
    printf("Worm init complete.\n");

    free(sumA); free(sumA_a); free(sumA_b);
    free(sumB); free(sumB_a); free(sumB_b);
}

/* ── Encryptionizer certificates (polynomial basis) ──
 * G-points recomputed with correct root-swap detection (compute_correct_G_points.py)
 * Format: { BaseP_hex, Gx, Gy, Qx, Qy }
 * Note: in distributed mode, G/Q come from server /api/job — these are for standalone only. */
static const char *enc_certs[][5] = {
    /* Cert 0  BaseP=0x13A01749 (swap=YES) */
    {"13A01749","1952892A658DEBB8292D3B373F4F5","00CD0EC1724401109BBE19EB852D1",
     "05E9A1BB1FCF4A0C69ADF8DE84B7B","0470A7241915434099880B52E996C"},
    /* Cert 1  BaseP=0xABDBB584 (swap=no) */
    {"ABDBB584","1CC0620705931707F3C35A6CBFBB5","0C5AA839839B5F3C8A480C7231521",
     "03C8386EA4F5D60831D28FE7F30D9","0E5D9414286E465AE86540B8B1121"},
    /* Cert 2  BaseP=0x502629ED (swap=YES) */
    {"502629ED","077BF5869D20E525C549DBC27E67B","1ADAB3C16AF9720029BEBBDFE721B",
     "006B47346D02672FD3106B7E91371","00669470772BAD94D09FFA965A469"},
    /* Cert 3  BaseP=0xC07966CB (swap=YES) */
    {"C07966CB","07DC6D75D63B23576DCC717CFE1D9","18191693B84B25F06DA6AE28D057D",
     "0116AD17D8EFE522D40C0E79F192D","19799A77ACAA89E756FF131D10F31"},
    /* Cert 4  BaseP=0x1F5C7A88 (swap=YES) */
    {"1F5C7A88","0CE02BFEEA0C22490858EE46BD675","177B1F758D4D17EAF374EAD90D783",
     "0ABC05668097CB51D07B407934165","116D4E5F09656668CD26F88EF4CBF"},
    /* Cert 5  BaseP=0x80671E67 (swap=no) */
    {"80671E67","0733047463BE4DF9FD8878811FFF9","13ED7DECD1BF6192E01E956D4A2F3",
     "057C2D5E83C8C93111E41499D87E7","1A4181F15617BB06F511E03E2A767"},
    /* Cert 6  BaseP=0xC1F7F755 (swap=YES) ← ENDGAME target */
    {"C1F7F755","10F2C397CA2D4ABB13FBA7BFFFA95","1A3D81BD511A62CE29B358D2AFCCE",
     "1A103B8147D1D1B9F2D0D76A86FCF","10FB3F3F075FDA6EFBAB1B9CE548E"},
    /* Cert 7  BaseP=0xD4F2660B (swap=YES, eff_root=1) */
    {"D4F2660B","1BBD3F2BAC518236B73B2927CC7BB","00E7F70BD2439FC3513FEA4E61E5E",
     "1FC43A1687296529299C1C5C5A43F","1D9EC5F70BCA079AB8F7C83142F0F"},
    /* Cert 8  BaseP=0xDFEF6B26 (swap=no) */
    {"DFEF6B26","04E7E7C29D1998137FB7BEE5EA225","13981580AA6C24C918D12EFFC7502",
     "1B8FC0706A32CE179E641D5CC1B97","0046BEA6EC25EC256D82FFB6BCE68"},
    /* Cert 9  BaseP=0xF18E9FBE (swap=YES) */
    {"F18E9FBE","1A101B0C438CDD338C80EF7BBA06B","0CDA9A1850CEB5BC9D93077DCAB4F",
     "1EF119F76D0A965DC20D7D9C300A3","06E1568EDA9A0F3FF2325E7821D68"},
    /* Cert 10 BaseP=0xCEA3AC24 (swap=no) */
    {"CEA3AC24","16EF1BB1AA3A7C724DFD99B75673D","1656B2082F090852580DB31BB21DD",
     "175B5B10706626C70A5B0E9F43B0F","19195BBC2A6967644A14250473596"},
    /* Cert 11 BaseP=0x84EB520F (swap=YES) */
    {"84EB520F","18EC5B62B51281C591F1017E7C757","053E49B2881036A68A9337B14621C",
     "138EAD61AE6D9E60A6515D34FC371","004D1DB747FC9B632A25C2D12E515"},
};

/* ── Checkpoint / Resume ── */
#define CKPT_MAGIC     0xECDC0002
#define CKPT_VERSION   1
#define SAVE_INTERVAL  300  /* auto-save every 5 minutes */

typedef struct {
    uint32_t magic;
    uint32_t version;
    int      dp_bits;
    int      num_worms;
    int      ht_bits;
    int      use_v964;
    int      cert_idx;
    int      dp_check_int;
    uint64_t total_iters;
    uint64_t total_dp;
    uint64_t ht_count;
    uint64_t rng_seed;
    int      launch;
    int      walk_r;
} ckpt_header_t;

/* Global signal flag for Ctrl+C */
static volatile int g_interrupted = 0;
#ifdef _WIN32
static BOOL WINAPI ctrl_handler(DWORD type) {
    (void)type;
    g_interrupted = 1;
    fprintf(stderr, "\n[!] Ctrl+C: saving checkpoint before exit...\n");
    return TRUE;
}
#else
static void sig_handler(int sig) { (void)sig; g_interrupted = 1; }
#endif

static int save_checkpoint(const char *path,
                           const ckpt_header_t *hdr,
                           const walk_t *walk_table,
                           const worm_t *worms,
                           const htable_t *ht)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror("checkpoint save"); return -1; }

    fwrite(hdr, sizeof(*hdr), 1, f);
    fwrite(walk_table, sizeof(walk_t), hdr->walk_r, f);
    fwrite(worms, sizeof(worm_t), hdr->num_worms, f);

    /* Hash table: write only occupied entries to save disk space */
    uint64_t occ = hdr->ht_count;
    fwrite(&occ, sizeof(occ), 1, f);
    for (uint64_t i = 0; i < (1ULL << hdr->ht_bits); i++) {
        if (ht->entries[i].occupied)
            fwrite(&ht->entries[i], sizeof(ht_entry_t), 1, f);
    }

    fclose(f);
    return 0;
}

static int load_checkpoint(const char *path,
                           ckpt_header_t *hdr,
                           walk_t **walk_table,
                           worm_t **worms,
                           htable_t *ht,
                           uint64_t *out_total_iters,
                           uint64_t *out_total_dp,
                           uint64_t *out_rng_seed,
                           int *out_launch)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror("checkpoint load"); return -1; }

    fread(hdr, sizeof(*hdr), 1, f);
    if (hdr->magic != CKPT_MAGIC || hdr->version != CKPT_VERSION) {
        fprintf(stderr, "Bad checkpoint magic/version\n");
        fclose(f); return -1;
    }

    *walk_table = (walk_t*)malloc(hdr->walk_r * sizeof(walk_t));
    fread(*walk_table, sizeof(walk_t), hdr->walk_r, f);

    *worms = (worm_t*)malloc(hdr->num_worms * sizeof(worm_t));
    fread(*worms, sizeof(worm_t), hdr->num_worms, f);

    /* Hash table */
    if (ht_init(ht, hdr->ht_bits) < 0) { fclose(f); return -1; }
    uint64_t occ = 0;
    fread(&occ, sizeof(occ), 1, f);
    for (uint64_t i = 0; i < occ; i++) {
        ht_entry_t e;
        fread(&e, sizeof(e), 1, f);
        /* Direct insert by hash */
        uint64_t idx = ht_hash(&e.key, ht->capacity);
        for (uint64_t j = 0; j < ht->capacity; j++) {
            uint64_t slot = (idx + j) & (ht->capacity - 1);
            if (!ht->entries[slot].occupied) {
                ht->entries[slot] = e;
                ht->count++;
                break;
            }
        }
    }

    *out_total_iters = hdr->total_iters;
    *out_total_dp = hdr->total_dp;
    *out_rng_seed = hdr->rng_seed;
    *out_launch = hdr->launch;

    fclose(f);
    return 0;
}

/* ═══════════════════════════════════════════════════════════
 * Async DP sender — background thread for HTTP POST /api/dp
 *
 * Protocol:
 *   1. Main thread builds JSON, waits for done_event (previous send done)
 *   2. Main checks solved/project_changed flags from previous response
 *   3. Main sets pending_json, signals wake_event, continues to next kernel
 *   4. Sender wakes, POSTs, parses response, sets flags, signals done_event
 *
 * The GPU kernel takes ~430ms, the HTTP POST takes ~100ms.
 * The sender finishes well before the next submit, so the main thread
 * almost never blocks (GPU utilization goes from ~81% to ~100%).
 * ═══════════════════════════════════════════════════════════ */
#ifdef _WIN32

typedef struct {
    HANDLE          thread;
    HANDLE          wake_event;     /* auto-reset: main → sender */
    HANDLE          done_event;     /* manual-reset: sender → main (initially signaled) */
    volatile LONG   running;
    volatile LONG   solved;
    volatile LONG   project_changed;
    dp_t           *pending_dps;    /* DP array, owned by sender after handoff (sender frees) */
    uint32_t        pending_dp_count; /* number of DPs in pending_dps */
    char            worker_id[128]; /* copy of worker name for JSON serialization */
    char            project_id[64]; /* copy for project_id change detection */
    char            solution[256];  /* solution string if solved */
    http_persistent_t http;         /* DEDICATED persistent connection (isolated from main thread) */
    char            server_url[512]; /* server URL for autonomous reconnect */
} dp_sender_t;

static dp_sender_t g_dp_sender;

static unsigned __stdcall dp_sender_func(void *arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g_dp_sender.running, 1, 1)) {
        /* Wait for work or timeout (1s) for clean shutdown check */
        WaitForSingleObject(g_dp_sender.wake_event, 1000);

        dp_t    *dps   = g_dp_sender.pending_dps;
        uint32_t count = g_dp_sender.pending_dp_count;
        if (!dps || count == 0) {
            /* Spurious wake or shutdown — free if allocated, signal done */
            if (dps) { free(dps); g_dp_sender.pending_dps = NULL; }
            g_dp_sender.pending_dp_count = 0;
            SetEvent(g_dp_sender.done_event);
            continue;
        }

        /* ── Build JSON from dp_t array (serialization OFF the GPU thread) ── */
        size_t json_cap = 256 + (size_t)count * 256;
        char *json = (char *)malloc(json_cap);
        int pos = snprintf(json, json_cap,
            "{\"worker_id\":\"%s\",\"project_id\":\"%s\",\"dps\":[",
            g_dp_sender.worker_id, g_dp_sender.project_id);
        for (uint32_t i = 0; i < count && pos < (int)json_cap - 256; i++) {
            if (i > 0) json[pos++] = ',';
            pos += snprintf(json + pos, json_cap - pos,
                "{\"cx_hi\":\"%016llX\",\"cx_lo\":\"%016llX\","
                "\"a_hi\":\"%016llX\",\"a_lo\":\"%016llX\","
                "\"b_hi\":\"%016llX\",\"b_lo\":\"%016llX\","
                "\"frob\":%d}",
                (unsigned long long)dps[i].canon_x.hi,
                (unsigned long long)dps[i].canon_x.lo,
                (unsigned long long)dps[i].a.hi,
                (unsigned long long)dps[i].a.lo,
                (unsigned long long)dps[i].b.hi,
                (unsigned long long)dps[i].b.lo,
                dps[i].frob_idx);
        }
        pos += snprintf(json + pos, json_cap - pos, "]}");

        /* ── Send via DEDICATED persistent connection ──
         * On failure: reconnect and retry once. */
        http_response_t resp;
        int rc = http_persistent_post_json_inst(&g_dp_sender.http, "/api/dp", json, &resp);

        if (rc != 0 || resp.status_code != 200) {
            fprintf(stderr, "[SENDER] DP POST failed (rc=%d, status=%d), reconnecting...\n",
                    rc, resp.status_code);
            http_free(&resp);
            http_persistent_close_inst(&g_dp_sender.http);
            http_persistent_open_inst(&g_dp_sender.http, g_dp_sender.server_url);
            rc = http_persistent_post_json_inst(&g_dp_sender.http, "/api/dp", json, &resp);
            if (rc != 0 || resp.status_code != 200) {
                fprintf(stderr, "[SENDER] DP POST retry failed (rc=%d, status=%d) — %u DPs lost\n",
                        rc, resp.status_code, count);
            }
        }

        if (rc == 0 && resp.body) {
            if (json_get_bool(resp.body, "solved")) {
                char *sol = json_get_string(resp.body, "solution");
                if (sol) {
                    strncpy(g_dp_sender.solution, sol, sizeof(g_dp_sender.solution) - 1);
                    g_dp_sender.solution[sizeof(g_dp_sender.solution) - 1] = 0;
                    free(sol);
                }
                InterlockedExchange(&g_dp_sender.solved, 1);
            }
            char *new_pid = json_get_string(resp.body, "project_id");
            if (new_pid) {
                if (g_dp_sender.project_id[0] &&
                    strcmp(new_pid, g_dp_sender.project_id) != 0) {
                    InterlockedExchange(&g_dp_sender.project_changed, 1);
                }
                free(new_pid);
            }
        }

        http_free(&resp);
        free(json);                         /* free JSON (built by sender) */
        free(dps);                          /* free DP array (received from main) */
        g_dp_sender.pending_dps = NULL;
        g_dp_sender.pending_dp_count = 0;

        /* Signal: send complete, results available */
        SetEvent(g_dp_sender.done_event);
    }
    return 0;
}

static int dp_sender_start(const char *project_id, const char *server_url,
                           const char *worker_id) {
    memset(&g_dp_sender, 0, sizeof(g_dp_sender));
    g_dp_sender.wake_event = CreateEvent(NULL, FALSE, FALSE, NULL); /* auto-reset */
    g_dp_sender.done_event = CreateEvent(NULL, TRUE, TRUE, NULL);   /* manual-reset, initially signaled */
    if (!g_dp_sender.wake_event || !g_dp_sender.done_event) return -1;

    strncpy(g_dp_sender.project_id, project_id ? project_id : "",
            sizeof(g_dp_sender.project_id) - 1);
    strncpy(g_dp_sender.worker_id, worker_id ? worker_id : "",
            sizeof(g_dp_sender.worker_id) - 1);

    /* Initialize sender's DEDICATED persistent connection (isolated from main thread) */
    strncpy(g_dp_sender.server_url, server_url ? server_url : "",
            sizeof(g_dp_sender.server_url) - 1);
    if (http_persistent_open_inst(&g_dp_sender.http, g_dp_sender.server_url) != 0) {
        fprintf(stderr, "[SENDER] Failed to open dedicated HTTP connection\n");
        return -1;
    }

    InterlockedExchange(&g_dp_sender.running, 1);

    g_dp_sender.thread = (HANDLE)_beginthreadex(NULL, 0, dp_sender_func, NULL, 0, NULL);
    if (!g_dp_sender.thread) {
        InterlockedExchange(&g_dp_sender.running, 0);
        http_persistent_close_inst(&g_dp_sender.http);
        return -1;
    }
    return 0;
}

static void dp_sender_stop(void) {
    if (!g_dp_sender.thread) return;

    InterlockedExchange(&g_dp_sender.running, 0);
    SetEvent(g_dp_sender.wake_event);  /* wake so it can see running==0 */
    WaitForSingleObject(g_dp_sender.thread, 5000);
    CloseHandle(g_dp_sender.thread);
    g_dp_sender.thread = NULL;

    if (g_dp_sender.pending_dps) {
        free(g_dp_sender.pending_dps);
        g_dp_sender.pending_dps = NULL;
    }
    if (g_dp_sender.wake_event) { CloseHandle(g_dp_sender.wake_event); g_dp_sender.wake_event = NULL; }
    if (g_dp_sender.done_event) { CloseHandle(g_dp_sender.done_event); g_dp_sender.done_event = NULL; }
    http_persistent_close_inst(&g_dp_sender.http);
}

#endif /* _WIN32 async DP sender */

/* ── MAIN ── */
int main(int argc, char **argv) {
    printf("============================================================\n");
    printf("  ECDLP GPU Solver v%s -- Per-step affine normalization\n", AGENT_VERSION);
    printf("  Curve: y^2+xy = x^3+x^2+1 over GF(2^113)\n");
    printf("  Walk: additive, affine partition (ld_madd_z1 + Itoh-Tsujii)\n");
    printf("  DP check: every step (already affine, no extra cost)\n");
    printf("============================================================\n\n");

    /* Config */
    int dp_bits = DP_BITS_DEFAULT;
    int block_size = BLOCK_SIZE;
    int grid_size = GRID_SIZE;
    int steps_launch = STEPS_PER_LAUNCH;
    int ht_bits = 25;
    int use_v964 = 0;
    int cert_idx = 0;
    int dp_check_int = DP_CHECK_INTERVAL;
    const char *ckpt_file = "ecdlp_checkpoint.bin";
    int do_resume = 0;
    int save_interval = SAVE_INTERVAL;
    int gpu_limit = 100;  /* percentage 1-100, duty-cycle throttling */
    int device_id = -1;   /* -1 = default, otherwise explicit GPU selection */
    char server_url[256] = "";
    char worker_name[128] = "Anonymous";
    char worker_notes[256] = "";

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dp-bits") && i+1<argc) dp_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks") && i+1<argc) grid_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i+1<argc) block_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i+1<argc) steps_launch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ht-bits") && i+1<argc) ht_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dp-interval") && i+1<argc) dp_check_int = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--v964")) use_v964 = 1;
        else if (!strcmp(argv[i], "--cert") && i+1<argc) cert_idx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--checkpoint") && i+1<argc) ckpt_file = argv[++i];
        else if (!strcmp(argv[i], "--resume")) do_resume = 1;
        else if (!strcmp(argv[i], "--save-interval") && i+1<argc) save_interval = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu-limit") && i+1<argc) {
            gpu_limit = atoi(argv[++i]);
            if (gpu_limit < 1) gpu_limit = 1;
            if (gpu_limit > 100) gpu_limit = 100;
        }
        else if (!strcmp(argv[i], "--server") && i+1<argc) {
            strncpy(server_url, argv[++i], 255); server_url[255] = 0;
        }
        else if (!strcmp(argv[i], "--worker-name") && i+1<argc) {
            strncpy(worker_name, argv[++i], 127); worker_name[127] = 0;
        }
        else if (!strcmp(argv[i], "--worker-notes") && i+1<argc) {
            strncpy(worker_notes, argv[++i], 255); worker_notes[255] = 0;
        }
        else if (!strcmp(argv[i], "--device") && i+1<argc) {
            device_id = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--list-devices")) {
            int ndev = 0;
            cudaGetDeviceCount(&ndev);
            if (ndev == 0) {
                printf("No CUDA-capable GPUs found.\n");
                return 1;
            }
            printf("Available CUDA devices:\n\n");
            for (int d = 0; d < ndev; d++) {
                cudaDeviceProp p;
                cudaGetDeviceProperties(&p, d);
                printf("  Device %d: %s\n", d, p.name);
                printf("            SM %d.%d, %d SMs, %.1f GB VRAM\n",
                       p.major, p.minor, p.multiProcessorCount,
                       p.totalGlobalMem/(1024.0*1024*1024));
            }
            printf("\nUse --device N to select a specific GPU.\n");
            return 0;
        }
        else if (!strcmp(argv[i], "--help")) {
            printf("Usage: solver_fast [options]\n"
                   "  --dp-bits N      DP bits (default: %d)\n"
                   "  --blocks N       Grid size (default: %d)\n"
                   "  --threads N      Block size (default: %d)\n"
                   "  --steps N        Steps/launch (default: %d)\n"
                   "  --ht-bits N      HT = 2^N entries (default: 25)\n"
                   "  --dp-interval N  DP check every N steps (default: %d)\n"
                   "  --v964           Test with known Armadillo v9.64 params\n"
                   "  --cert N         Encryptionizer cert 0-11 (default: 0)\n"
                   "  --checkpoint F   Checkpoint file (default: ecdlp_checkpoint.bin)\n"
                   "  --resume         Resume from checkpoint\n"
                   "  --save-interval N  Auto-save every N sec (default: %d)\n"
                   "  --gpu-limit N      GPU usage limit 1-100%% (default: 100)\n"
                   "  --device N         Select GPU device (default: 0)\n"
                   "  --list-devices     List available CUDA GPUs and exit\n"
                   "\nDistributed mode:\n"
                   "  --server URL       Connect to distributed server (agent mode)\n"
                   "  --worker-name S    Agent display name\n"
                   "  --worker-notes S   Agent notes (visible in dashboard)\n",
                   DP_BITS_DEFAULT, GRID_SIZE, BLOCK_SIZE, STEPS_PER_LAUNCH,
                   DP_CHECK_INTERVAL, SAVE_INTERVAL);
            return 0;
        }
    }

    int num_worms = block_size * grid_size;
    uint32_t dp_mask = (1U << dp_bits) - 1;
    uint64_t cycle_limit = (uint64_t)CYCLE_LIMIT_MULT << dp_bits;

    /* GPU selection */
    if (device_id >= 0) {
        int ndev = 0;
        cudaGetDeviceCount(&ndev);
        if (device_id >= ndev) {
            printf("ERROR: Device %d not found (only %d GPU%s available). Use --list-devices.\n",
                   device_id, ndev, ndev == 1 ? "" : "s");
            return 1;
        }
        cudaSetDevice(device_id);
    }

    /* GPU info */
    int dev; cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    printf("GPU: %s (SM %d.%d, %d SMs, %.1f GB)\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           prop.totalGlobalMem/(1024.0*1024*1024));
    printf("Config: %d blocks x %d threads = %d worms\n",
           grid_size, block_size, num_worms);
    printf("DP bits: %d, Steps/launch: %d, DP check: every %d steps\n",
           dp_bits, steps_launch, dp_check_int);
    if (gpu_limit < 100)
        printf("GPU limit: %d%% (duty-cycle throttling)\n", gpu_limit);
    printf("\n");

    /* Install Ctrl+C handler */
#ifdef _WIN32
    SetConsoleCtrlHandler(ctrl_handler, TRUE);
#else
    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);
#endif

    /* ═══════════════════════════════════════════════════════════
     * DISTRIBUTED AGENT MODE
     * Connects to server, fetches job, sends DPs via HTTP.
     * ═══════════════════════════════════════════════════════════ */
    if (strlen(server_url) > 0) {
        printf("*** DISTRIBUTED AGENT MODE v%s ***\n", AGENT_VERSION);
        printf("  Server: %s\n", server_url);
        printf("  Worker: %s\n", worker_name);
        if (strlen(worker_notes) > 0)
            printf("  Notes:  %s\n", worker_notes);

        /* Auto-tune grid size for detected GPU */
        grid_size = prop.multiProcessorCount * 8;
        num_worms = block_size * grid_size;
        printf("  Auto-tuned: %d blocks x %d threads = %d worms\n\n",
               grid_size, block_size, num_worms);

        /* 1. Register with server (retry forever until connected) */
        char reg_json[512];
        snprintf(reg_json, sizeof(reg_json),
            "{\"name\":\"%s\",\"gpu\":\"%s\",\"notes\":\"%s\",\"version\":\"%s\"}",
            worker_name, prop.name, worker_notes, AGENT_VERSION);
        char reg_url[512];
        snprintf(reg_url, sizeof(reg_url), "%s/api/register", server_url);
        http_response_t resp;
agent_retry:
        while ((http_post_json(reg_url, reg_json, &resp) < 0 || resp.status_code != 200) && !g_interrupted) {
            fprintf(stderr, "\rWaiting for server at %s ...   ", server_url);
            http_free(&resp);
            Sleep(5000);
        }
        if (g_interrupted) { http_free(&resp); return 1; }
        char *agent_worker_id = json_get_string(resp.body, "worker_id");
        printf("Registered as worker: %s\n", agent_worker_id ? agent_worker_id : "?");
        http_free(&resp);

        /* 2. Fetch job parameters */
        char job_url[512];
        snprintf(job_url, sizeof(job_url), "%s/api/job", server_url);
        while ((http_get(job_url, &resp) < 0 || resp.status_code != 200) && !g_interrupted) {
            fprintf(stderr, "\rWaiting for job from server ...   ");
            http_free(&resp);
            Sleep(5000);
        }
        if (g_interrupted) { http_free(&resp); free(agent_worker_id); return 1; }
        /* Check if already solved */
        if (json_get_bool(resp.body, "solved")) {
            printf("Job already solved!\n");
            char *sol = json_get_string(resp.body, "solution");
            if (sol) { printf("  Solution: %s\n", sol); free(sol); }
            http_free(&resp);
            free(agent_worker_id);
            return 0;
        }

        char *project_id = json_get_string(resp.body, "project_id");
        char *job_codename = json_get_string(resp.body, "codename");
        char *job_gx = json_get_string(resp.body, "gx");
        char *job_gy = json_get_string(resp.body, "gy");
        char *job_qx = json_get_string(resp.body, "qx");
        char *job_qy = json_get_string(resp.body, "qy");
        int job_dp_bits = json_get_int(resp.body, "dp_bits", dp_bits);
        char *job_walk_b64 = json_get_string(resp.body, "walk_table");

        printf("Project: %s\n", job_codename ? job_codename : "?");
        printf("  Project ID: %s\n", project_id ? project_id : "?");

        ecpt_t aG, aQ;
        if (job_gx) aG.x = fe_from_hex(job_gx);
        if (job_gy) aG.y = fe_from_hex(job_gy);
        if (job_qx) aQ.x = fe_from_hex(job_qx);
        if (job_qy) aQ.y = fe_from_hex(job_qy);
        aG.is_inf = 0; aQ.is_inf = 0;
        dp_bits = job_dp_bits;
        dp_mask = (1U << dp_bits) - 1;
        cycle_limit = (uint64_t)CYCLE_LIMIT_MULT << dp_bits;

        fe_print("  G.x", aG.x); fe_print("  G.y", aG.y);
        printf("  G on curve: %s\n", ec_on_curve(aG) ? "YES" : "NO!");
        fe_print("  Q.x", aQ.x); fe_print("  Q.y", aQ.y);
        printf("  Q on curve: %s\n", ec_on_curve(aQ) ? "YES" : "NO!");
        printf("  DP bits: %d\n\n", dp_bits);

        /* 3. Walk table: download from server or generate + upload */
        walk_t *a_walk = (walk_t*)malloc(WALK_R * sizeof(walk_t));
        if (job_walk_b64 && strlen(job_walk_b64) > 0) {
            printf("Downloading walk table from server...\n");
            size_t decoded = base64_decode(job_walk_b64, strlen(job_walk_b64),
                                           (unsigned char*)a_walk);
            if (decoded != WALK_R * sizeof(walk_t)) {
                fprintf(stderr, "Walk table decode error: got %zu, expected %d\n",
                        decoded, (int)(WALK_R * sizeof(walk_t)));
                free(a_walk); free(agent_worker_id); free(project_id);
                http_free(&resp);
                return 1;
            }
            printf("  Walk table loaded (%zu bytes)\n", decoded);
        } else {
            printf("Generating walk table (first agent)...\n");
            init_walk_table(a_walk, WALK_R, aG, aQ);
            /* Upload to server */
            char wt_url[512];
            snprintf(wt_url, sizeof(wt_url), "%s/api/job/walk-table", server_url);
            http_response_t wt_resp;
            http_post_binary(wt_url, a_walk, WALK_R * sizeof(walk_t), &wt_resp);
            printf("  Walk table uploaded (status: %d)\n", wt_resp.status_code);
            http_free(&wt_resp);
        }
        http_free(&resp);
        free(job_walk_b64); free(job_gx); free(job_gy); free(job_qx); free(job_qy);

        /* 4. Initialize worms (session-unique seed for diverse starting points) */
        uint64_t session_seed = (uint64_t)time(NULL) ^ ((uint64_t)GetCurrentProcessId() << 32);
        worm_t *a_worms = (worm_t*)malloc(num_worms * sizeof(worm_t));
        init_worms(a_worms, num_worms, a_walk, WALK_R, session_seed);
        printf("  Session seed: 0x%016llX\n", (unsigned long long)session_seed);

        /* 5. GPU allocations */
        worm_t *d_worms; dp_t *d_dp_out; uint32_t *d_dp_cnt; uint32_t *d_reset_cnt;
        cudaMalloc(&d_worms, num_worms * sizeof(worm_t));
        cudaMalloc(&d_dp_out, MAX_DP_OUTPUT * sizeof(dp_t));
        cudaMalloc(&d_dp_cnt, sizeof(uint32_t));
        cudaMalloc(&d_reset_cnt, sizeof(uint32_t));
        cudaMemcpy(d_worms, a_worms, num_worms * sizeof(worm_t), cudaMemcpyHostToDevice);
        cudaMemcpyToSymbol(d_walk_const, a_walk, WALK_R * sizeof(walk_t));
        {   /* Upload Frobenius lambda power table */
            sc_t h_lambda[113];
            init_lambda_table(h_lambda);
            cudaMemcpyToSymbol(d_lambda_pow, h_lambda, 113 * sizeof(sc_t));
        }
        dp_t *a_dp_out = (dp_t*)malloc(MAX_DP_OUTPUT * sizeof(dp_t));

        /* 5b. Open persistent HTTP connection + start async DP sender */
        if (http_persistent_open(server_url) < 0) {
            fprintf(stderr, "WARNING: Persistent HTTP connection failed, using per-request mode\n");
        }
        int async_dp = 0;
        #define DP_ACCUM_CAP 4096
        dp_t    *dp_accum = NULL;
        uint32_t dp_accum_count = 0;
        if (g_http_persist.initialized && dp_sender_start(project_id, server_url, agent_worker_id) == 0) {
            async_dp = 1;
            dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
            dp_accum_count = 0;
            printf("  Async DP sender: ACTIVE (buffered, non-blocking)\n");
        } else {
            printf("  Async DP sender: DISABLED (synchronous fallback)\n");
        }

        printf("\nStarting distributed Pollard's Rho...\n\n");

        /* 6. Main agent loop */
        time_t agent_start = time(NULL);
        uint64_t agent_iters = 0;
        uint64_t agent_total_resets = 0;
        int agent_launch = 0;
        time_t last_heartbeat = time(NULL);
        int agent_solved = 0;
        int hb_fail_count = 0;   /* consecutive heartbeat failures */
        uint64_t rng = session_seed;  /* Must include PID — shared time(NULL) caused identical resets across workers */

        /* DP duplicate tracking (local) — helps diagnose walk convergence */
        uint64_t agent_dp_total = 0;
        uint64_t agent_dp_new_local = 0;
        #define LOCAL_DP_BITS 16
        #define LOCAL_DP_CAP (1 << LOCAL_DP_BITS)
        typedef struct { fe_t key; int occupied; } local_dp_entry_t;
        local_dp_entry_t *local_dp_set = (local_dp_entry_t*)calloc(LOCAL_DP_CAP, sizeof(local_dp_entry_t));

        cudaEvent_t ev_s, ev_e;
        cudaEventCreate(&ev_s); cudaEventCreate(&ev_e);

        while (!agent_solved && !g_interrupted) {
            uint32_t zero = 0;
            cudaMemcpy(d_dp_cnt, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_reset_cnt, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);

            cudaEventRecord(ev_s);
            pollard_kernel<<<grid_size, block_size, 0>>>(
                d_worms, d_dp_out, d_dp_cnt, d_reset_cnt,
                dp_mask, steps_launch, cycle_limit,
                MAX_DP_OUTPUT, rng + agent_launch, dp_check_int);
            cudaEventRecord(ev_e);
            cudaDeviceSynchronize();

            /* Duty-cycle throttling */
            if (gpu_limit < 100) {
                float ms = 0;
                cudaEventElapsedTime(&ms, ev_s, ev_e);
                int sleep_ms = (int)(ms * (100 - gpu_limit) / gpu_limit);
                if (sleep_ms > 0) Sleep(sleep_ms);
            }

            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "\nCUDA error: %s\n", cudaGetErrorString(err));
                break;
            }

            uint32_t dp_found = 0;
            cudaMemcpy(&dp_found, d_dp_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            if (dp_found > MAX_DP_OUTPUT) dp_found = MAX_DP_OUTPUT;
            if (dp_found > 0)
                cudaMemcpy(a_dp_out, d_dp_out, dp_found*sizeof(dp_t), cudaMemcpyDeviceToHost);

            uint32_t resets_this_launch = 0;
            cudaMemcpy(&resets_this_launch, d_reset_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            agent_total_resets += resets_this_launch;

            uint64_t step_iters = (uint64_t)num_worms * steps_launch;
            agent_iters += step_iters;
            agent_launch++;
            rng += agent_launch;

            /* Health check on first launch */
            if (agent_iters == step_iters && dp_found > 0) {
                printf("First launch: %u DPs found\n", dp_found);
                int ncheck = (dp_found < 3) ? dp_found : 3;
                for (int v = 0; v < ncheck; v++) {
                    ecpt_t vG = ec_mul(a_dp_out[v].a, aG);
                    ecpt_t vQ = ec_mul(a_dp_out[v].b, aQ);
                    ecpt_t vR = ec_add_full(vG, vQ);
                    canon_t vc = ec_canonicalize(vR);
                    int ok = !vR.is_inf && fe_equal(vc.canon_x, a_dp_out[v].canon_x);
                    printf("  DP[%d] verify: %s\n", v, ok ? "OK" : "FAIL!");
                }
            }

            /* Track local DP duplicates */
            if (dp_found > 0 && local_dp_set) {
                int batch_new = 0, batch_dup = 0;
                for (uint32_t di = 0; di < dp_found; di++) {
                    agent_dp_total++;
                    fe_t cx = a_dp_out[di].canon_x;
                    uint64_t dh = (cx.lo * 14695981039346656037ULL) ^ cx.hi;
                    uint64_t slot = dh & (LOCAL_DP_CAP - 1);
                    int found = 0;
                    for (int probe = 0; probe < 64; probe++) {
                        uint64_t s = (slot + probe) & (LOCAL_DP_CAP - 1);
                        if (!local_dp_set[s].occupied) {
                            local_dp_set[s].key = cx;
                            local_dp_set[s].occupied = 1;
                            agent_dp_new_local++;
                            batch_new++;
                            found = 1;
                            break;
                        }
                        if (fe_equal(local_dp_set[s].key, cx)) {
                            batch_dup++;
                            found = 1;
                            break;
                        }
                    }
                    if (!found) batch_new++; /* table full, assume new */
                }
                if (batch_dup > 0 || (agent_dp_total > 0 && agent_dp_total % 200 < dp_found)) {
                    double local_dup_pct = (agent_dp_total > 0) ?
                        100.0 * (1.0 - (double)agent_dp_new_local / agent_dp_total) : 0.0;
                    printf("\n[DP] %llu sent, %llu unique (%.1f%% dup rate)\n",
                           (unsigned long long)agent_dp_total,
                           (unsigned long long)agent_dp_new_local,
                           local_dup_pct);
                }
            }

            /* ── Accumulate DPs + non-blocking flush to sender ── */
            if (dp_found > 0 && project_id && async_dp) {
                /* Append DPs to accumulation buffer */
                uint32_t space = DP_ACCUM_CAP - dp_accum_count;
                uint32_t to_copy = dp_found < space ? dp_found : space;
                if (to_copy > 0) {
                    memcpy(dp_accum + dp_accum_count, a_dp_out, to_copy * sizeof(dp_t));
                    dp_accum_count += to_copy;
                }
                if (to_copy < dp_found) {
                    /* Buffer full — force-wait for sender (safety valve) */
                    WaitForSingleObject(g_dp_sender.done_event, INFINITE);
                    /* Flush what we have */
                    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
                    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
                    ResetEvent(g_dp_sender.done_event);
                    g_dp_sender.pending_dps = batch;
                    g_dp_sender.pending_dp_count = dp_accum_count;
                    SetEvent(g_dp_sender.wake_event);
                    /* Copy overflow DPs */
                    uint32_t overflow = dp_found - to_copy;
                    memcpy(dp_accum, a_dp_out + to_copy, overflow * sizeof(dp_t));
                    dp_accum_count = overflow;
                }
            } else if (dp_found > 0 && project_id && !async_dp) {
                /* ── SYNC FALLBACK: original behavior ── */
                size_t json_cap = 256 + dp_found * 256;
                char *json_buf = (char *)malloc(json_cap);
                int pos = snprintf(json_buf, json_cap,
                    "{\"worker_id\":\"%s\",\"project_id\":\"%s\",\"dps\":[",
                    agent_worker_id ? agent_worker_id : "", project_id);
                for (uint32_t i = 0; i < dp_found && pos < (int)json_cap - 256; i++) {
                    if (i > 0) json_buf[pos++] = ',';
                    pos += snprintf(json_buf + pos, json_cap - pos,
                        "{\"cx_hi\":\"%016llX\",\"cx_lo\":\"%016llX\","
                        "\"a_hi\":\"%016llX\",\"a_lo\":\"%016llX\","
                        "\"b_hi\":\"%016llX\",\"b_lo\":\"%016llX\","
                        "\"frob\":%d}",
                        (unsigned long long)a_dp_out[i].canon_x.hi,
                        (unsigned long long)a_dp_out[i].canon_x.lo,
                        (unsigned long long)a_dp_out[i].a.hi,
                        (unsigned long long)a_dp_out[i].a.lo,
                        (unsigned long long)a_dp_out[i].b.hi,
                        (unsigned long long)a_dp_out[i].b.lo,
                        a_dp_out[i].frob_idx);
                }
                pos += snprintf(json_buf + pos, json_cap - pos, "]}");
                char dp_url[512];
                snprintf(dp_url, sizeof(dp_url), "%s/api/dp", server_url);
                http_response_t dp_resp;
                if (http_post_json(dp_url, json_buf, &dp_resp) == 0 && dp_resp.body) {
                    if (json_get_bool(dp_resp.body, "solved")) {
                        printf("\n\n*** SERVER REPORTS: SOLUTION FOUND! ***\n");
                        char *sol = json_get_string(dp_resp.body, "solution");
                        if (sol) { printf("  k = %s\n", sol); free(sol); }
                        agent_solved = 1;
                    }
                    char *new_pid = json_get_string(dp_resp.body, "project_id");
                    if (new_pid && project_id && strcmp(new_pid, project_id) != 0) {
                        printf("\n[!] Project changed on server. Restarting...\n");
                        free(new_pid); http_free(&dp_resp); free(json_buf);
                        break;
                    }
                    if (new_pid) free(new_pid);
                }
                http_free(&dp_resp);
                free(json_buf);
            }

            /* ── Non-blocking: check sender status + flush accumulated DPs ── */
            if (async_dp) {
                if (WaitForSingleObject(g_dp_sender.done_event, 0) == WAIT_OBJECT_0) {
                    /* Sender is idle — check flags from previous send */
                    if (InterlockedCompareExchange(&g_dp_sender.solved, 1, 1)) {
                        printf("\n\n*** SERVER REPORTS: SOLUTION FOUND! ***\n");
                        if (g_dp_sender.solution[0])
                            printf("  k = %s\n", g_dp_sender.solution);
                        agent_solved = 1;
                    }
                    if (InterlockedCompareExchange(&g_dp_sender.project_changed, 1, 1)) {
                        printf("\n[!] Project changed on server. Restarting...\n");
                        break;
                    }
                    /* Flush accumulated DPs to sender */
                    if (dp_accum_count > 0) {
                        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
                        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
                        ResetEvent(g_dp_sender.done_event);
                        g_dp_sender.pending_dps = batch;
                        g_dp_sender.pending_dp_count = dp_accum_count;
                        SetEvent(g_dp_sender.wake_event);
                        dp_accum_count = 0;  /* buffer flushed */
                    }
                }
                /* If sender is busy: DPs stay in accum, GPU keeps running */
            }

            /* Periodic heartbeat (every 10 seconds) */
            time_t now = time(NULL);
            int hb_failed = 0;
            if (difftime(now, last_heartbeat) >= 10) {
                double elapsed = difftime(now, agent_start);
                double speed = (elapsed > 0) ? agent_iters / elapsed : 0;

                char hb_json[512];
                snprintf(hb_json, sizeof(hb_json),
                    "{\"worker_id\":\"%s\",\"speed\":%.0f,\"total_iters\":%llu,\"total_resets\":%llu}",
                    agent_worker_id ? agent_worker_id : "",
                    speed, (unsigned long long)agent_iters,
                    (unsigned long long)agent_total_resets);

                /* Heartbeat ALWAYS uses per-request HTTP (not persistent connection).
                 * This avoids thread contention with the async DP sender, which has
                 * its own dedicated persistent connection.  Heartbeat is only 1x/10s,
                 * so the ~200ms overhead of per-request HTTP is negligible. */
                http_response_t hb_resp;
                int hb_ok;
                {
                    char hb_url[512];
                    snprintf(hb_url, sizeof(hb_url), "%s/api/heartbeat", server_url);
                    hb_ok = http_post_json(hb_url, hb_json, &hb_resp);
                }
                if (hb_ok == 0 && hb_resp.status_code == 200 && hb_resp.body) {
                    hb_fail_count = 0;
                    if (json_get_bool(hb_resp.body, "solved")) {
                        printf("\n\n*** SERVER REPORTS: SOLUTION FOUND! ***\n");
                        agent_solved = 1;
                    }
                } else {
                    hb_failed = 1;
                    /* 404 = server restarted, doesn't know us → reconnect NOW */
                    if (hb_ok == 0 && hb_resp.status_code == 404) {
                        printf("\n\nServer returned 404 (unknown worker), reconnecting...\n");
                        http_free(&hb_resp);
                        break;
                    }
                    hb_fail_count++;
                    /* After 6 consecutive failures (~60s), reconnect */
                    if (hb_fail_count >= 6) {
                        printf("\n\nServer unreachable for 60s, will reconnect...\n");
                        http_free(&hb_resp);
                        break;
                    }
                }
                http_free(&hb_resp);
                last_heartbeat = now;
            }

            /* Progress display */
            {
                double elapsed = difftime(now, agent_start);
                if (elapsed < 0.001) elapsed = 0.001;
                double speed = agent_iters / elapsed;
                const char *unit = "iter/s"; double dspeed = speed;
                if (speed > 1e9) { dspeed = speed/1e9; unit = "G iter/s"; }
                else if (speed > 1e6) { dspeed = speed/1e6; unit = "M iter/s"; }
                if (hb_failed)
                    printf("\n[%s][%7.0fs] %.2f %s | %.3e iters | SERVER OFFLINE - retrying...\n",
                           job_codename ? job_codename : "?",
                           elapsed, dspeed, unit, (double)agent_iters);
                else
                    printf("\r[%s][%7.0fs] %.2f %s | %.3e iters | DP:%u R:%llu   ",
                           job_codename ? job_codename : "?",
                           elapsed, dspeed, unit, (double)agent_iters,
                           dp_found, (unsigned long long)agent_total_resets);
                fflush(stdout);
            }
        }

        /* Print final DP stats */
        if (local_dp_set) {
            double final_dup_pct = (agent_dp_total > 0) ?
                100.0 * (1.0 - (double)agent_dp_new_local / agent_dp_total) : 0.0;
            printf("\n[DP-FINAL] Total DPs: %llu, Locally unique: %llu, Local dup rate: %.1f%%\n",
                   (unsigned long long)agent_dp_total,
                   (unsigned long long)agent_dp_new_local,
                   final_dup_pct);
            free(local_dp_set);
            local_dp_set = NULL;
        }

        /* Cleanup async DP sender + persistent connection */
        if (async_dp) {
            /* Wait for any in-flight send to complete */
            WaitForSingleObject(g_dp_sender.done_event, 5000);
            /* Flush remaining buffered DPs before stopping */
            if (dp_accum_count > 0) {
                dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
                memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
                ResetEvent(g_dp_sender.done_event);
                g_dp_sender.pending_dps = batch;
                g_dp_sender.pending_dp_count = dp_accum_count;
                SetEvent(g_dp_sender.wake_event);
                WaitForSingleObject(g_dp_sender.done_event, 5000);
                dp_accum_count = 0;
            }
            dp_sender_stop();
            async_dp = 0;
        }
        http_persistent_close();

        /* Cleanup GPU resources */
        cudaEventDestroy(ev_s); cudaEventDestroy(ev_e);
        cudaFree(d_worms); cudaFree(d_dp_out); cudaFree(d_dp_cnt); cudaFree(d_reset_cnt);
        free(a_worms); free(a_walk); free(a_dp_out);
        free(dp_accum); dp_accum = NULL;
        free(agent_worker_id); free(project_id); free(job_codename);

        if (agent_solved) {
            printf("\n\nAgent mode finished (SOLVED!).\n");
            return 0;
        }
        if (g_interrupted) {
            printf("\n\nAgent mode finished (interrupted).\n");
            return 1;
        }

        /* Server went down or project changed — reconnect */
        printf("\n\nReconnecting to server...\n");
        Sleep(3000);
        goto agent_retry;
    }

    /* ═══════ STANDALONE MODE (below) ═══════ */

    /* Set up curve points */
    ecpt_t G, Q;
    if (use_v964) {
        printf("Target: Armadillo v9.64 (known secret for testing)\n");
        G.x = fe_from_hex("1C1A1BB26597755705B9D996CC209");
        G.y = fe_from_hex("7229DDE3CDDFAC01016B1E84D648");
        Q.x = fe_from_hex("4CA5BE7E12F5B8C8CAA93744E99");
        Q.y = fe_from_hex("788BCC901CC832FAA020610A14EB");
    } else {
        if (cert_idx < 0 || cert_idx > 11) cert_idx = 0;
        printf("Target: Encryptionizer Cert %d (BaseP=0x%s)\n",
               cert_idx, enc_certs[cert_idx][0]);
        G.x = fe_from_hex(enc_certs[cert_idx][1]);
        G.y = fe_from_hex(enc_certs[cert_idx][2]);
        Q.x = fe_from_hex(enc_certs[cert_idx][3]);
        Q.y = fe_from_hex(enc_certs[cert_idx][4]);
    }
    G.is_inf = 0; Q.is_inf = 0;

    fe_print("  G.x", G.x); fe_print("  G.y", G.y);
    printf("  G on curve: %s\n", ec_on_curve(G) ? "YES" : "NO!");
    fe_print("  Q.x", Q.x); fe_print("  Q.y", Q.y);
    printf("  Q on curve: %s\n\n", ec_on_curve(Q) ? "YES" : "NO!");

    /* Walk table, worms, hash table — fresh or from checkpoint */
    walk_t *h_walk = NULL;
    worm_t *h_worms = NULL;
    htable_t ht;
    memset(&ht, 0, sizeof(ht));
    uint64_t total_iters = 0, total_dp = 0;
    uint64_t rng_seed = (uint64_t)time(NULL);
    int launch = 0;

    if (do_resume) {
        printf("Resuming from checkpoint: %s\n", ckpt_file);
        ckpt_header_t chdr;
        if (load_checkpoint(ckpt_file, &chdr, &h_walk, &h_worms, &ht,
                            &total_iters, &total_dp, &rng_seed, &launch) < 0) {
            fprintf(stderr, "Failed to load checkpoint!\n");
            return 1;
        }
        /* Override config from checkpoint */
        dp_bits = chdr.dp_bits;
        dp_mask = (1U << dp_bits) - 1;
        dp_check_int = chdr.dp_check_int;
        ht_bits = chdr.ht_bits;
        num_worms = chdr.num_worms;
        cycle_limit = (uint64_t)CYCLE_LIMIT_MULT << dp_bits;

        printf("  Restored: %.3e iters, %llu DPs, %llu HT entries, launch=%d\n",
               (double)total_iters, (unsigned long long)total_dp,
               (unsigned long long)ht.count, launch);
    } else {
        h_walk = (walk_t*)malloc(WALK_R * sizeof(walk_t));
        init_walk_table(h_walk, WALK_R, G, Q);

        h_worms = (worm_t*)malloc(num_worms * sizeof(worm_t));
        init_worms(h_worms, num_worms, h_walk, WALK_R, rng_seed);

        if (ht_init(&ht, ht_bits) < 0) return 1;
    }

    /* GPU alloc */
    worm_t *d_worms;
    dp_t   *d_dp_out;  uint32_t *d_dp_cnt; uint32_t *d_reset_cnt;

    cudaMalloc(&d_worms, num_worms * sizeof(worm_t));
    cudaMalloc(&d_dp_out, MAX_DP_OUTPUT * sizeof(dp_t));
    cudaMalloc(&d_dp_cnt, sizeof(uint32_t));
    cudaMalloc(&d_reset_cnt, sizeof(uint32_t));

    cudaMemcpy(d_worms, h_worms, num_worms * sizeof(worm_t), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_walk_const, h_walk, WALK_R * sizeof(walk_t));
    {   /* Upload Frobenius lambda power table */
        sc_t h_lambda[113];
        init_lambda_table(h_lambda);
        cudaMemcpyToSymbol(d_lambda_pow, h_lambda, 113 * sizeof(sc_t));
    }

    dp_t *h_dp_out = (dp_t*)malloc(MAX_DP_OUTPUT * sizeof(dp_t));
    size_t shared_size = 0;

    printf("\n%s Pollard's Rho (projective)...\n\n",
           do_resume ? "Resuming" : "Starting");

    /* Main loop */
    time_t start_time = time(NULL);
    uint64_t session_iters = 0;
    int solved = 0;
    time_t last_save = time(NULL);

    /* Duty-cycle throttling state */
    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    while (!solved && !g_interrupted) {
        uint32_t zero = 0;
        cudaMemcpy(d_dp_cnt, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_reset_cnt, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);

        cudaEventRecord(ev_start);
        pollard_kernel<<<grid_size, block_size, shared_size>>>(
            d_worms, d_dp_out, d_dp_cnt, d_reset_cnt,
            dp_mask, steps_launch, cycle_limit,
            MAX_DP_OUTPUT, rng_seed + launch, dp_check_int);
        cudaEventRecord(ev_stop);

        cudaDeviceSynchronize();

        /* Duty-cycle throttling: sleep proportionally to reduce GPU usage */
        if (gpu_limit < 100) {
            float kernel_ms = 0;
            cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop);
            /* sleep_ms = kernel_ms * (100 - gpu_limit) / gpu_limit */
            int sleep_ms = (int)(kernel_ms * (100 - gpu_limit) / gpu_limit);
            if (sleep_ms > 0) {
#ifdef _WIN32
                Sleep(sleep_ms);
#else
                usleep(sleep_ms * 1000);
#endif
            }
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "\nCUDA error: %s\n", cudaGetErrorString(err));
            break;
        }

        uint32_t dp_found = 0;
        cudaMemcpy(&dp_found, d_dp_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (dp_found > MAX_DP_OUTPUT) dp_found = MAX_DP_OUTPUT;
        if (dp_found > 0)
            cudaMemcpy(h_dp_out, d_dp_out, dp_found*sizeof(dp_t), cudaMemcpyDeviceToHost);

        uint64_t step_iters = (uint64_t)num_worms * steps_launch;
        total_iters += step_iters;
        session_iters += step_iters;
        total_dp += dp_found;
        launch++;

        /* Quick health check on first launch of session */
        if (session_iters == step_iters && dp_found > 0) {
            printf("First launch: %u DPs found\n", dp_found);
            int ncheck = (dp_found < 5) ? dp_found : 5;
            for (int v = 0; v < ncheck; v++) {
                ecpt_t aG = ec_mul(h_dp_out[v].a, G);
                ecpt_t bQ = ec_mul(h_dp_out[v].b, Q);
                ecpt_t R = ec_add_full(aG, bQ);
                canon_t can_expected = ec_canonicalize(R);
                int ok = !R.is_inf && ec_on_curve(R) &&
                         fe_equal(can_expected.canon_x, h_dp_out[v].canon_x);
                printf("  DP[%d] verify: a*G+b*Q on curve=%s, canon match=%s\n",
                       v, ec_on_curve(R) ? "yes" : "NO", ok ? "OK" : "FAIL!");
            }
        }

        /* Process DPs */
        for (uint32_t i = 0; i < dp_found; i++) {
            ht_entry_t match;
            int res = ht_insert(&ht, &h_dp_out[i], &match);
            if (res == 1) {
                printf("\n\n*** COLLISION at iter %.3e ***\n", (double)total_iters);
                sc_t k;
                if (try_solve(&h_dp_out[i], &match, G, Q, &k)) {
                    printf("============================================================\n");
                    printf("  *** SOLUTION FOUND! ***\n");
                    printf("  k = 0x%013llX%016llX\n",
                           (unsigned long long)k.hi, (unsigned long long)k.lo);
                    ecpt_t Qv = ec_mul(k, G);
                    printf("  k*G == Q: %s\n",
                           !Qv.is_inf && fe_equal(Qv.x,Q.x) && fe_equal(Qv.y,Q.y) ?
                           "YES!" : "NO");
                    time_t end = time(NULL);
                    double elapsed = difftime(end, start_time);
                    printf("  Total iters: %.3e | DPs: %llu | HT: %llu\n",
                           (double)total_iters,
                           (unsigned long long)total_dp,
                           (unsigned long long)ht.count);
                    printf("  Session: %.1f sec (%.2f hours), %.2f M iter/s\n",
                           elapsed, elapsed/3600, session_iters/elapsed/1e6);
                    printf("============================================================\n");
                    solved = 1; break;
                }
                printf("  (Collision did not yield solution)\n");
            } else if (res == -1) {
                fprintf(stderr, "HT full! Increase --ht-bits\n");
                break;
            }
        }

        /* Progress */
        time_t now = time(NULL);
        double elapsed = difftime(now, start_time);
        if (elapsed < 0.001) elapsed = 0.001;
        double speed = session_iters / elapsed;
        const char *unit = "iter/s"; double dspeed = speed;
        if (speed > 1e9) { dspeed = speed/1e9; unit = "G iter/s"; }
        else if (speed > 1e6) { dspeed = speed/1e6; unit = "M iter/s"; }
        printf("\r[%7.0fs] %.2f %s | %.3e iters | DP:%llu HT:%llu   ",
               elapsed, dspeed, unit, (double)total_iters,
               (unsigned long long)total_dp,
               (unsigned long long)ht.count);
        fflush(stdout);

        rng_seed += launch;

        /* Auto-save checkpoint */
        if (!solved && difftime(now, last_save) >= save_interval) {
            printf("\n[*] Auto-saving checkpoint to %s...", ckpt_file);
            fflush(stdout);
            /* Download worm states from GPU */
            cudaMemcpy(h_worms, d_worms, num_worms * sizeof(worm_t), cudaMemcpyDeviceToHost);
            ckpt_header_t chdr = {};
            chdr.magic = CKPT_MAGIC; chdr.version = CKPT_VERSION;
            chdr.dp_bits = dp_bits; chdr.num_worms = num_worms;
            chdr.ht_bits = ht_bits; chdr.use_v964 = use_v964;
            chdr.cert_idx = cert_idx; chdr.dp_check_int = dp_check_int;
            chdr.total_iters = total_iters; chdr.total_dp = total_dp;
            chdr.ht_count = ht.count; chdr.rng_seed = rng_seed;
            chdr.launch = launch; chdr.walk_r = WALK_R;
            if (save_checkpoint(ckpt_file, &chdr, h_walk, h_worms, &ht) == 0)
                printf(" done (%.3e iters, %llu HT)\n",
                       (double)total_iters, (unsigned long long)ht.count);
            else
                printf(" FAILED!\n");
            last_save = now;
        }
    }

    /* Save checkpoint on exit (Ctrl+C or end of loop) */
    if (!solved) {
        printf("\n[*] Saving final checkpoint to %s...", ckpt_file);
        fflush(stdout);
        cudaMemcpy(h_worms, d_worms, num_worms * sizeof(worm_t), cudaMemcpyDeviceToHost);
        ckpt_header_t chdr = {};
        chdr.magic = CKPT_MAGIC; chdr.version = CKPT_VERSION;
        chdr.dp_bits = dp_bits; chdr.num_worms = num_worms;
        chdr.ht_bits = ht_bits; chdr.use_v964 = use_v964;
        chdr.cert_idx = cert_idx; chdr.dp_check_int = dp_check_int;
        chdr.total_iters = total_iters; chdr.total_dp = total_dp;
        chdr.ht_count = ht.count; chdr.rng_seed = rng_seed;
        chdr.launch = launch; chdr.walk_r = WALK_R;
        if (save_checkpoint(ckpt_file, &chdr, h_walk, h_worms, &ht) == 0)
            printf(" done\n");
        else
            printf(" FAILED!\n");
        printf("[*] Resume with: solver_fast --resume --checkpoint %s\n", ckpt_file);
    }

    /* Cleanup */
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_worms);
    cudaFree(d_dp_out); cudaFree(d_dp_cnt); cudaFree(d_reset_cnt);
    free(h_worms); free(h_walk); free(h_dp_out);
    free(ht.entries);
    return solved ? 0 : 1;
}
