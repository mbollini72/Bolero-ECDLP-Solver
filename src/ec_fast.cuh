/* ============================================================
 * ec_fast.cuh — Optimized EC operations on y^2+xy = x^3+x^2+1
 *
 * Affine coordinates with Montgomery batch inversion.
 * Frobenius σ(x,y) = (x^2, y^2) for Koblitz walk.
 * ============================================================ */
#ifndef EC_FAST_CUH
#define EC_FAST_CUH

#include "gf2_fast.cuh"

/* ── EC point (affine) ── */
typedef struct {
    fe_t x, y;
    int  is_inf;
} ecpt_t;

/* ── 112-bit scalar ── */
typedef struct {
    uint64_t lo, hi;
} sc_t;

/* Subgroup order n = 5192296858534827627896703833467507
 * = 0x0000FFFFFFFFFFFFFFFDBF91AF6DEA73 */
#define SC_ORDER_LO  0xFFFDBF91AF6DEA73ULL
#define SC_ORDER_HI  0x0000FFFFFFFFFFFFULL

/* ── Helper constructors (MSVC-compatible, no compound literals) ── */
static HD sc_t sc_make(uint64_t lo, uint64_t hi) {
    sc_t r; r.lo = lo; r.hi = hi; return r;
}

static HD ecpt_t ecpt_make(fe_t x, fe_t y, int is_inf) {
    ecpt_t r; r.x = x; r.y = y; r.is_inf = is_inf; return r;
}

static HD ecpt_t ecpt_inf(void) {
    ecpt_t r; r.x = FE_ZERO; r.y = FE_ZERO; r.is_inf = 1; return r;
}

/* ── Scalar arithmetic mod n ── */
static HD sc_t sc_zero(void) { return sc_make(0, 0); }

static HD int sc_is_zero(sc_t a) { return (a.lo | a.hi) == 0; }

static HD sc_t sc_add(sc_t a, sc_t b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = (lo < a.lo) ? 1 : 0;
    uint64_t hi = a.hi + b.hi + carry;
    if (hi > SC_ORDER_HI || (hi == SC_ORDER_HI && lo >= SC_ORDER_LO)) {
        uint64_t borrow = (lo < SC_ORDER_LO) ? 1 : 0;
        lo -= SC_ORDER_LO;
        hi -= SC_ORDER_HI + borrow;
    }
    return sc_make(lo, hi);
}

static HD sc_t sc_sub(sc_t a, sc_t b) {
    if (a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo)) {
        uint64_t borrow = (a.lo < b.lo) ? 1 : 0;
        return sc_make(a.lo - b.lo, a.hi - b.hi - borrow);
    } else {
        uint64_t lo = a.lo + SC_ORDER_LO;
        uint64_t carry = (lo < a.lo) ? 1 : 0;
        uint64_t hi = a.hi + SC_ORDER_HI + carry;
        uint64_t borrow = (lo < b.lo) ? 1 : 0;
        lo -= b.lo;
        hi -= b.hi + borrow;
        return sc_make(lo, hi);
    }
}

/* Scalar negation: -s mod ORDER = ORDER - s */
static HD sc_t sc_neg(sc_t s) {
    if (sc_is_zero(s)) return s;
    uint64_t borrow = (SC_ORDER_LO < s.lo) ? 1ULL : 0ULL;
    return sc_make(SC_ORDER_LO - s.lo, SC_ORDER_HI - s.hi - borrow);
}

/* Reference (bit-scan) scalar multiply — kept for host-side and verification */
static HD sc_t sc_mul128_ref(sc_t a, sc_t b) {
    sc_t result = sc_zero();
    sc_t acc = a;
    uint64_t blo = b.lo, bhi = b.hi;
    for (int i = 0; i < 64 && (blo | bhi); i++) {
        if (blo & 1) result = sc_add(result, acc);
        acc = sc_add(acc, acc);
        blo >>= 1;
    }
    for (int i = 0; i < 48 && bhi; i++) {
        if (bhi & 1) result = sc_add(result, acc);
        acc = sc_add(acc, acc);
        bhi >>= 1;
    }
    return result;
}

/* ── OPT-2: Hardware-accelerated scalar multiply mod ORDER ──
 *
 * Uses 7 hardware 64-bit multiplies (__umul64hi) + modular reduction
 * via the identity: 2^112 ≡ C (mod ORDER), where C = 0x2406E5092158D (50-bit).
 *
 * Inputs:  a, b < ORDER (112-bit each)
 * Output:  (a * b) mod ORDER
 *
 * Steps:
 *   1. Compute full 224-bit product via schoolbook 64×64
 *   2. Split at bit 112: product = high * 2^112 + low
 *   3. Reduce: result = high * C + low  (158-bit intermediate)
 *   4. Split again at bit 112, reduce once more (≤ 92-bit correction)
 *   5. At most 2 conditional subtractions of ORDER
 */
#ifdef __CUDA_ARCH__
#define SC_RED_C 0x2406E5092158DULL  /* 2^112 - ORDER (50-bit) */

static DI sc_t sc_mul128_hw(sc_t a, sc_t b) {
    /* ── 1. Full 224-bit product in 4 words: w3:w2:w1:w0 ── */
    uint64_t p0l = a.lo * b.lo;
    uint64_t p0h = __umul64hi(a.lo, b.lo);

    uint64_t p1l = a.lo * b.hi;           /* ≤ 112-bit */
    uint64_t p1h = __umul64hi(a.lo, b.hi);

    uint64_t p2l = a.hi * b.lo;           /* ≤ 112-bit */
    uint64_t p2h = __umul64hi(a.hi, b.lo);

    uint64_t p3l = a.hi * b.hi;           /* ≤ 96-bit */
    uint64_t p3h = __umul64hi(a.hi, b.hi);

    uint64_t w0 = p0l;

    /* w1 = p0h + p1l + p2l (carry → c1) */
    uint64_t w1 = p0h + p1l;
    uint64_t c1 = (w1 < p0h) ? 1ULL : 0ULL;
    uint64_t t  = w1 + p2l;
    c1 += (t < w1) ? 1ULL : 0ULL;
    w1 = t;

    /* w2 = p1h + p2h + p3l + c1 (carry → c2) */
    uint64_t w2 = p1h + p2h;
    uint64_t c2 = (w2 < p1h) ? 1ULL : 0ULL;
    t = w2 + p3l;
    c2 += (t < w2) ? 1ULL : 0ULL;
    w2 = t;
    t = w2 + c1;
    c2 += (t < w2) ? 1ULL : 0ULL;
    w2 = t;

    /* w3 = p3h + c2 */
    uint64_t w3 = p3h + c2;

    /* ── 2. Split at bit 112 ──
     * low:  bits [0,111]   = w0 + (w1 & 0xFFFFFFFFFFFF) << 64
     * high: bits [112,223] = (w1>>48) | (w2<<16) + ((w2>>48)|(w3<<16)) << 64
     */
    uint64_t lo_lo = w0;
    uint64_t lo_hi = w1 & 0xFFFFFFFFFFFFULL;

    uint64_t hi_lo = (w1 >> 48) | (w2 << 16);
    uint64_t hi_hi = ((w2 >> 48) | (w3 << 16)) & 0xFFFFFFFFFFFFULL;

    /* ── 3. First reduction: high * C ──
     * high is 112-bit, C is 50-bit → product ≤ 162-bit
     */
    uint64_t m0  = hi_lo * SC_RED_C;
    uint64_t m0h = __umul64hi(hi_lo, SC_RED_C);
    uint64_t m1  = hi_hi * SC_RED_C;              /* 48+46=94 bit */
    uint64_t m1h = __umul64hi(hi_hi, SC_RED_C);   /* ≤ 30-bit */

    /* mid = m0 + (m0h + m1)*2^64 + m1h*2^128 */
    uint64_t mid0 = m0;
    uint64_t mid1 = m0h + m1;
    uint64_t mc   = (mid1 < m0h) ? 1ULL : 0ULL;
    uint64_t mid2 = m1h + mc;

    /* result = low + mid */
    uint64_t r0 = lo_lo + mid0;
    uint64_t rc = (r0 < lo_lo) ? 1ULL : 0ULL;
    t = lo_hi + mid1;
    uint64_t tc = (t < lo_hi) ? 1ULL : 0ULL;
    uint64_t r1 = t + rc;
    tc += (r1 < t) ? 1ULL : 0ULL;
    uint64_t r2 = mid2 + tc;

    /* ── 4. Second reduction: split r at bit 112 ── */
    uint64_t f_lo_lo = r0;
    uint64_t f_lo_hi = r1 & 0xFFFFFFFFFFFFULL;

    uint64_t extra = (r1 >> 48) | (r2 << 16);     /* ≤ ~46-bit */

    /* extra * C: ≤ 92-bit, fits in 128 bits */
    uint64_t e0  = extra * SC_RED_C;
    uint64_t e0h = __umul64hi(extra, SC_RED_C);

    /* final = f_lo + e */
    uint64_t f0 = f_lo_lo + e0;
    uint64_t fc = (f0 < f_lo_lo) ? 1ULL : 0ULL;
    uint64_t f1 = f_lo_hi + e0h + fc;

    /* ── 5. Conditional subtractions (at most 2) ── */
    sc_t result;
    result.lo = f0;
    result.hi = f1;

    /* First subtraction */
    if (result.hi > SC_ORDER_HI ||
        (result.hi == SC_ORDER_HI && result.lo >= SC_ORDER_LO)) {
        uint64_t new_lo = result.lo - SC_ORDER_LO;
        uint64_t borrow = (result.lo < SC_ORDER_LO) ? 1ULL : 0ULL;
        result.hi = result.hi - SC_ORDER_HI - borrow;
        result.lo = new_lo;
    }
    /* Second subtraction (rare edge case) */
    if (result.hi > SC_ORDER_HI ||
        (result.hi == SC_ORDER_HI && result.lo >= SC_ORDER_LO)) {
        uint64_t new_lo = result.lo - SC_ORDER_LO;
        uint64_t borrow = (result.lo < SC_ORDER_LO) ? 1ULL : 0ULL;
        result.hi = result.hi - SC_ORDER_HI - borrow;
        result.lo = new_lo;
    }

    return result;
}
#endif /* __CUDA_ARCH__ */

static HD sc_t sc_mul128(sc_t a, sc_t b) {
#ifdef __CUDA_ARCH__
    return sc_mul128_hw(a, b);
#else
    return sc_mul128_ref(a, b);
#endif
}

static HD sc_t sc_inv(sc_t a) {
    sc_t result = sc_make(1, 0);
    sc_t base = a;
    uint64_t elo = SC_ORDER_LO - 2;
    uint64_t ehi = SC_ORDER_HI;
    for (int i = 0; i < 64; i++) {
        if (elo & 1) result = sc_mul128(result, base);
        base = sc_mul128(base, base);
        elo >>= 1;
    }
    for (int i = 0; i < 48; i++) {
        if (ehi & 1) result = sc_mul128(result, base);
        base = sc_mul128(base, base);
        ehi >>= 1;
    }
    return result;
}

/* ── EC point operations ── */

/* Check if point is on curve y^2+xy = x^3+x^2+1 */
static HD int ec_on_curve(ecpt_t P) {
    if (P.is_inf) return 1;
    fe_t x2 = fe_sqr(P.x);
    fe_t x3 = fe_mul(P.x, x2);
    fe_t lhs = fe_add(fe_sqr(P.y), fe_mul(P.x, P.y));
    fe_t rhs = fe_add(fe_add(x3, x2), FE_ONE);
    return fe_equal(lhs, rhs);
}

/* Point addition (affine): R = P + Q */
static HD ecpt_t ec_add_full(ecpt_t P, ecpt_t Q) {
    if (P.is_inf) return Q;
    if (Q.is_inf) return P;

    fe_t dx = fe_add(P.x, Q.x);

    if (fe_is_zero(dx)) {
        if (fe_equal(P.y, fe_add(Q.x, Q.y)))
            return ecpt_inf();
        if (fe_is_zero(P.x))
            return ecpt_inf();
        fe_t lam = fe_add(P.x, fe_mul(P.y, fe_inv(P.x)));
        fe_t x3 = fe_add(fe_add(fe_sqr(lam), lam), FE_ONE);
        fe_t y3 = fe_add(fe_add(fe_sqr(P.x), fe_mul(lam, x3)), x3);
        return ecpt_make(x3, y3, 0);
    }

    fe_t dy = fe_add(P.y, Q.y);
    fe_t dx_inv = fe_inv(dx);
    fe_t lam = fe_mul(dy, dx_inv);
    fe_t x3 = fe_add(fe_add(fe_add(fe_add(fe_sqr(lam), lam), P.x), Q.x), FE_ONE);
    fe_t y3 = fe_add(fe_add(fe_mul(lam, fe_add(P.x, x3)), x3), P.y);
    return ecpt_make(x3, y3, 0);
}

/* Point doubling */
static HD ecpt_t ec_dbl(ecpt_t P) {
    if (P.is_inf || fe_is_zero(P.x))
        return ecpt_inf();
    fe_t lam = fe_add(P.x, fe_mul(P.y, fe_inv(P.x)));
    fe_t x3 = fe_add(fe_add(fe_sqr(lam), lam), FE_ONE);
    fe_t y3 = fe_add(fe_add(fe_sqr(P.x), fe_mul(lam, x3)), x3);
    return ecpt_make(x3, y3, 0);
}

/* Point negation: -(x,y) = (x, x+y) */
static HD ecpt_t ec_neg(ecpt_t P) {
    if (P.is_inf) return P;
    return ecpt_make(P.x, fe_add(P.x, P.y), 0);
}

/* Frobenius: σ(x,y) = (x^2, y^2) */
static HD ecpt_t ec_frob(ecpt_t P) {
    if (P.is_inf) return P;
    return ecpt_make(fe_sqr(P.x), fe_sqr(P.y), 0);
}

/* Frobenius k times: σ^k(x,y) = (x^(2^k), y^(2^k)) */
static HD ecpt_t ec_frob_k(ecpt_t P, int k) {
    if (P.is_inf) return P;
    return ecpt_make(fe_sqr_k(P.x, k), fe_sqr_k(P.y, k), 0);
}

/* Scalar multiplication (double-and-add) */
static HD ecpt_t ec_mul(sc_t k, ecpt_t P) {
    ecpt_t R = ecpt_inf();
    ecpt_t Q = P;
    uint64_t klo = k.lo, khi = k.hi;
    for (int i = 0; i < 64; i++) {
        if (klo & 1) R = ec_add_full(R, Q);
        Q = ec_add_full(Q, Q);
        klo >>= 1;
    }
    for (int i = 0; i < 48; i++) {
        if (khi & 1) R = ec_add_full(R, Q);
        Q = ec_add_full(Q, Q);
        khi >>= 1;
    }
    return R;
}

/* ──────────────────────────────────────────────────────────
 * Montgomery batch inversion
 *
 * Given N values a[0..N-1], compute inv[0..N-1] = a[i]^(-1)
 * using 1 inversion + 3(N-1) multiplications.
 *
 * scratch[] must have space for N fe_t elements.
 * ────────────────────────────────────────────────────────── */
static HD void fe_batch_inv(fe_t *vals, fe_t *results, fe_t *scratch, int N) {
    if (N == 0) return;

    scratch[0] = vals[0];
    for (int i = 1; i < N; i++)
        scratch[i] = fe_mul(scratch[i-1], vals[i]);

    fe_t inv_prod = fe_inv(scratch[N-1]);

    for (int i = N - 1; i > 0; i--) {
        results[i] = fe_mul(inv_prod, scratch[i-1]);
        inv_prod = fe_mul(inv_prod, vals[i]);
    }
    results[0] = inv_prod;
}

/* ── Canonicalization under Frobenius ──
 * Frobenius orbit: { σ^i(P) : i = 0..112 }  (113 elements, since λ^113 ≡ 1)
 * Canonical x = lexicographically smallest x-coordinate in orbit.
 *
 * Negation -(x,y) = (x, x⊕y) preserves x but changes y.
 * Negation canonicalization is done SEPARATELY in the walk kernel
 * (after Frobenius lift): pick y = min(y, x⊕y), negate scalars if swapped.
 * Combined: walk is invariant under Frobenius AND negation → N_eff = ORDER/226. */
typedef struct {
    fe_t canon_x;
    int  frob_idx;
    int  negated;
} canon_t;

static HD canon_t ec_canonicalize(ecpt_t P) {
    canon_t best;
    best.canon_x = P.x;
    best.frob_idx = 0;
    best.negated = 0;

    fe_t curr_x = P.x;
    for (int i = 1; i < 113; i++) {
        curr_x = fe_sqr(curr_x);
        if (fe_cmp(curr_x, best.canon_x) < 0) {
            best.canon_x = curr_x;
            best.frob_idx = i;
        }
    }
    return best;
}

/* Canonical x from field element only (no full point needed).
 * Returns lex-min x in Frobenius orbit {x^(2^i) : i=0..112}
 * and the index i that achieves the minimum. */
static HD canon_t ec_canon_x(fe_t x) {
    canon_t best;
    best.canon_x = x;
    best.frob_idx = 0;
    best.negated = 0;

    fe_t curr = x;
    for (int i = 1; i < 113; i++) {
        curr = fe_sqr(curr);
        if (fe_cmp(curr, best.canon_x) < 0) {
            best.canon_x = curr;
            best.frob_idx = i;
        }
    }
    return best;
}

#endif /* EC_FAST_CUH */
