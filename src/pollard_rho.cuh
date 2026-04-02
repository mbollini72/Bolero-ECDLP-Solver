#ifndef POLLARD_RHO_CUH
#define POLLARD_RHO_CUH

#include "ec_point.cuh"

/* ============================================================
 * Pollard's Rho Walk — GPU Kernel
 *
 * Uses r-adding walk with distinguished points.
 * Each thread manages one "worm" (random walk instance).
 * ============================================================ */

/* ── Xorshift64 RNG step ── */
static __device__ __forceinline__ uint64_t xorshift64(uint64_t *state) {
    uint64_t s = *state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *state = s;
    return s;
}

/* ── Restart a worm from a walk table entry ──
 * Picks a random entry, possibly adding two entries together
 * to avoid self-referencing (same partition → dx=0) loops. */
static __device__ __forceinline__ void worm_restart(
    worm_state_t *w, const walk_entry_t *walk_table,
    uint32_t walk_r, uint64_t *rng)
{
    uint32_t p1 = (uint32_t)(xorshift64(rng) % walk_r);
    uint32_t p2 = (uint32_t)(xorshift64(rng) % walk_r);

    /* Ensure p1 != p2 so the combined start point is NOT a walk_table entry,
       which prevents the immediate dx=0 self-reference problem. */
    if (p2 == p1) p2 = (p1 + 1) % walk_r;

    /* Start at S[p1] + S[p2] — requires an addition, but prevents
       the walk from immediately hitting dx=0. We compute this inline
       using a direct inversion since restarts are rare. */
    gf2_113_t dx = gf2_add(&walk_table[p1].S.x, &walk_table[p2].S.x);

    if (!gf2_is_zero(&dx)) {
        gf2_113_t dx_inv = gf2_inv(&dx);
        w->R = ec_add_with_inv(&walk_table[p1].S, &walk_table[p2].S, &dx_inv);
        w->a = scalar_add_mod(&walk_table[p1].c, &walk_table[p2].c);
        w->b = scalar_add_mod(&walk_table[p1].d, &walk_table[p2].d);
    } else {
        /* Extremely unlikely: two different S entries have same x.
           Just use S[p1] and accept the small chance of dx=0 on first step. */
        w->R = walk_table[p1].S;
        w->a = walk_table[p1].c;
        w->b = walk_table[p1].d;
    }
    w->R.is_inf = 0;
    w->steps = 0;
}

/* ── Main Pollard's Rho kernel (simple, one inversion per thread per step) ── */
__global__ void pollard_rho_kernel(
    worm_state_t   *worms,
    walk_entry_t   *walk_table,
    dp_record_t    *dp_output,
    uint32_t       *dp_count,
    uint32_t        dp_mask,
    uint32_t        walk_r,
    int             steps_per_launch,
    uint64_t        cycle_threshold,
    uint32_t        max_dp,
    uint64_t        rng_seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    worm_state_t w = worms[tid];
    uint64_t rng = rng_seed ^ ((uint64_t)tid * 6364136223846793005ULL + 1442695040888963407ULL);

    /* If worm is in invalid state, restart */
    if (w.R.is_inf) {
        worm_restart(&w, walk_table, walk_r, &rng);
    }

    for (int step = 0; step < steps_per_launch; step++) {
        /* Determine partition from low bits of current x */
        uint32_t p = w.R.x.w[0] % walk_r;

        /* Compute denominator for point addition */
        gf2_113_t dx = gf2_add(&w.R.x, &walk_table[p].S.x);

        /* Handle dx == 0 (same x-coordinate): try next partition */
        if (gf2_is_zero(&dx)) {
            p = (p + 1) % walk_r;
            dx = gf2_add(&w.R.x, &walk_table[p].S.x);
            if (gf2_is_zero(&dx)) {
                /* Still zero — extremely rare. Restart worm. */
                worm_restart(&w, walk_table, walk_r, &rng);
                continue;
            }
        }

        /* Inversion */
        gf2_113_t dx_inv = gf2_inv(&dx);

        /* Point addition */
        ec_point_t new_R = ec_add_with_inv(&w.R, &walk_table[p].S, &dx_inv);

        /* Update coefficients */
        w.a = scalar_add_mod(&w.a, &walk_table[p].c);
        w.b = scalar_add_mod(&w.b, &walk_table[p].d);
        w.R = new_R;
        w.steps++;

        /* DP check — skip bit 0 which is always 1 for points on this curve
         * (x3[0] = x1[0]+x2[0]+a = 1+1+1 = 1 in GF(2) when a=1) */
        if (((w.R.x.w[0] >> 1) & dp_mask) == 0) {
            uint32_t frob_idx, neg;
            gf2_113_t canon_x = ec_canonicalize(&w.R, &frob_idx, &neg);

            uint32_t idx = atomicAdd(dp_count, 1);
            if (idx < max_dp) {
                dp_output[idx].canon_x = canon_x;
                dp_output[idx].a = w.a;
                dp_output[idx].b = w.b;
                dp_output[idx].frob_index = frob_idx;
                dp_output[idx].negated = neg;
            }

            /* Do NOT restart — keep walking! Two merged walks will
             * produce the same DP with different (a,b) = collision. */
            w.steps = 0; /* Reset step counter for cycle detection */
        }

        /* Fruitless cycle detection: restart only if stuck in short loop */
        if (w.steps > cycle_threshold) {
            worm_restart(&w, walk_table, walk_r, &rng);
        }
    }

    worms[tid] = w;
}

/* ── Batched kernel with Montgomery trick ── */
__global__ void pollard_rho_kernel_batched(
    worm_state_t   *worms,
    walk_entry_t   *walk_table,
    dp_record_t    *dp_output,
    uint32_t       *dp_count,
    uint32_t        dp_mask,
    uint32_t        walk_r,
    int             steps_per_launch,
    uint64_t        cycle_threshold,
    uint32_t        max_dp,
    uint64_t        rng_seed
) {
    extern __shared__ char shared_mem[];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int ltid = threadIdx.x;
    int block_size = blockDim.x;

    gf2_113_t *denoms  = (gf2_113_t *)(shared_mem);
    gf2_113_t *prefix  = denoms + block_size;
    gf2_113_t *inv_out = prefix + block_size;

    worm_state_t w = worms[tid];
    uint64_t rng = rng_seed ^ ((uint64_t)tid * 6364136223846793005ULL + 1442695040888963407ULL);

    if (w.R.is_inf) {
        worm_restart(&w, walk_table, walk_r, &rng);
    }

    for (int step = 0; step < steps_per_launch; step++) {
        /* Phase 1: Each thread computes its partition and denominator */
        uint32_t p = w.R.x.w[0] % walk_r;
        int needs_restart = 0;

        denoms[ltid] = gf2_add(&w.R.x, &walk_table[p].S.x);
        if (gf2_is_zero(&denoms[ltid])) {
            p = (p + 1) % walk_r;
            denoms[ltid] = gf2_add(&w.R.x, &walk_table[p].S.x);
            if (gf2_is_zero(&denoms[ltid])) {
                needs_restart = 1;
                denoms[ltid] = gf2_one();
            }
        }
        __syncthreads();

        /* Phase 2: Montgomery batch inversion (thread 0 does it all) */
        if (ltid == 0) {
            prefix[0] = denoms[0];
            for (int i = 1; i < block_size; i++) {
                prefix[i] = gf2_mul(&prefix[i-1], &denoms[i]);
            }
            gf2_113_t inv_total = gf2_inv(&prefix[block_size - 1]);
            for (int i = block_size - 1; i > 0; i--) {
                inv_out[i] = gf2_mul(&prefix[i-1], &inv_total);
                inv_total = gf2_mul(&inv_total, &denoms[i]);
            }
            inv_out[0] = inv_total;
        }
        __syncthreads();

        /* Phase 3: Point additions and DP checks */
        if (needs_restart) {
            worm_restart(&w, walk_table, walk_r, &rng);
        } else {
            w.R = ec_add_with_inv(&w.R, &walk_table[p].S, &inv_out[ltid]);
            w.a = scalar_add_mod(&w.a, &walk_table[p].c);
            w.b = scalar_add_mod(&w.b, &walk_table[p].d);
            w.steps++;

            if (((w.R.x.w[0] >> 1) & dp_mask) == 0) {
                uint32_t frob_idx, neg;
                gf2_113_t canon_x = ec_canonicalize(&w.R, &frob_idx, &neg);

                uint32_t idx = atomicAdd(dp_count, 1);
                if (idx < max_dp) {
                    dp_output[idx].canon_x = canon_x;
                    dp_output[idx].a = w.a;
                    dp_output[idx].b = w.b;
                    dp_output[idx].frob_index = frob_idx;
                    dp_output[idx].negated = neg;
                }
                w.steps = 0; /* Reset for cycle detection only */
            }

            if (w.steps > cycle_threshold) {
                worm_restart(&w, walk_table, walk_r, &rng);
            }
        }
        __syncthreads();
    }

    worms[tid] = w;
}

#endif /* POLLARD_RHO_CUH */
