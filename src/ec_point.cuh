#ifndef EC_POINT_CUH
#define EC_POINT_CUH

#include "gf2_113.cuh"

/* ============================================================
 * Elliptic Curve Operations on binary Koblitz curve
 *   y^2 + xy = x^3 + x^2 + 1   over GF(2^113)
 *   (a = 1, b = 1)
 *
 * All operations in affine coordinates, polynomial basis
 * mod x^113 + x^9 + 1.
 * ============================================================ */

/* ── Point at infinity ── */
static HD ec_point_t ec_inf(void) {
    ec_point_t p;
    p.x = gf2_zero();
    p.y = gf2_zero();
    p.is_inf = 1;
    return p;
}

static HD int ec_is_inf(const ec_point_t *p) {
    return p->is_inf;
}

/* ── Point equality ── */
static HD int ec_equal(const ec_point_t *p, const ec_point_t *q) {
    if (p->is_inf && q->is_inf) return 1;
    if (p->is_inf || q->is_inf) return 0;
    return gf2_equal(&p->x, &q->x) && gf2_equal(&p->y, &q->y);
}

/* ── Point negation: -(x,y) = (x, x+y) ──
 * Note: on y^2+xy=x^3+ax^2+b, the negation is (x, x+y). */
static HD ec_point_t ec_neg(const ec_point_t *p) {
    if (p->is_inf) return ec_inf();
    ec_point_t r;
    r.x = p->x;
    r.y = gf2_add(&p->x, &p->y);
    r.is_inf = 0;
    return r;
}

/* ── Point addition: P + Q (P != Q, neither infinity) ──
 * λ = (y1 + y2) / (x1 + x2)
 * x3 = λ^2 + λ + x1 + x2 + a    (a=1)
 * y3 = λ(x1 + x3) + x3 + y1 */
static HD ec_point_t ec_add(const ec_point_t *p, const ec_point_t *q) {
    if (p->is_inf) return *q;
    if (q->is_inf) return *p;

    /* Check if P == Q → use doubling */
    if (gf2_equal(&p->x, &q->x)) {
        if (gf2_equal(&p->y, &q->y)) {
            /* P == Q: need doubling — handled separately */
            /* For now, just flag; caller should use ec_dbl */
        }
        /* P == -Q: y2 = x1 + y1 → x1+y2 = x1+x1+y1 = y1 (in GF(2)) */
        /* Actually if x1==x2 and y1!=y2, then P = -Q, result is infinity */
        gf2_113_t sum_y = gf2_add(&p->y, &q->y);
        if (gf2_is_zero(&sum_y) || gf2_equal(&sum_y, &p->x)) {
            /* If y1+y2 == 0 or y1==y2 with x1==x2, let's check properly */
        }
        /* For binary curves: P + (-P) where -P=(x,x+y): x1==x2 and y1+y2==x1 */
        gf2_113_t check = gf2_add(&p->y, &q->y);
        if (gf2_equal(&check, &p->x)) {
            return ec_inf(); /* P + (-P) = O */
        }
        /* x1 == x2 and y1 == y2 → doubling */
        if (gf2_equal(&p->y, &q->y)) {
            /* Fall through to doubling logic */
            goto do_double;
        }
        /* Should not reach here if points are valid */
        return ec_inf();
    }

    {
        /* Normal addition: x1 != x2 */
        gf2_113_t dx = gf2_add(&p->x, &q->x);  /* x1 + x2 */
        gf2_113_t dy = gf2_add(&p->y, &q->y);  /* y1 + y2 */
        gf2_113_t dx_inv = gf2_inv(&dx);
        gf2_113_t lam = gf2_mul(&dy, &dx_inv);  /* λ = (y1+y2)/(x1+x2) */

        gf2_113_t lam2 = gf2_sqr(&lam);         /* λ^2 */
        gf2_113_t a_coeff = gf2_one();           /* a = 1 */

        /* x3 = λ^2 + λ + x1 + x2 + a */
        gf2_113_t x3 = gf2_add(&lam2, &lam);
        x3 = gf2_add(&x3, &dx);                 /* + (x1+x2) */
        x3 = gf2_add(&x3, &a_coeff);            /* + 1 */

        /* y3 = λ(x1 + x3) + x3 + y1 */
        gf2_113_t x1_x3 = gf2_add(&p->x, &x3);
        gf2_113_t y3 = gf2_mul(&lam, &x1_x3);
        y3 = gf2_add(&y3, &x3);
        y3 = gf2_add(&y3, &p->y);

        ec_point_t r;
        r.x = x3; r.y = y3; r.is_inf = 0;
        return r;
    }

do_double:;
    /* Point doubling: 2P */
    {
        if (gf2_is_zero(&p->x)) return ec_inf();

        gf2_113_t x_inv = gf2_inv(&p->x);
        gf2_113_t yx = gf2_mul(&p->y, &x_inv);  /* y/x */
        gf2_113_t lam = gf2_add(&p->x, &yx);     /* λ = x + y/x */

        gf2_113_t lam2 = gf2_sqr(&lam);
        gf2_113_t a_coeff = gf2_one();

        /* x3 = λ^2 + λ + a */
        gf2_113_t x3 = gf2_add(&lam2, &lam);
        x3 = gf2_add(&x3, &a_coeff);

        /* y3 = x1^2 + (λ+1)*x3 */
        gf2_113_t x1_sq = gf2_sqr(&p->x);
        gf2_113_t lam_1 = gf2_add(&lam, &a_coeff);  /* λ + 1 */
        gf2_113_t y3 = gf2_mul(&lam_1, &x3);
        y3 = gf2_add(&y3, &x1_sq);

        ec_point_t r;
        r.x = x3; r.y = y3; r.is_inf = 0;
        return r;
    }
}

/* ── Explicit point doubling: 2P ── */
static HD ec_point_t ec_dbl(const ec_point_t *p) {
    if (p->is_inf) return ec_inf();
    if (gf2_is_zero(&p->x)) return ec_inf();

    gf2_113_t x_inv = gf2_inv(&p->x);
    gf2_113_t yx = gf2_mul(&p->y, &x_inv);
    gf2_113_t lam = gf2_add(&p->x, &yx);       /* λ = x + y/x */

    gf2_113_t lam2 = gf2_sqr(&lam);
    gf2_113_t one = gf2_one();

    /* x3 = λ^2 + λ + 1 (a=1) */
    gf2_113_t x3 = gf2_add(&lam2, &lam);
    x3 = gf2_add(&x3, &one);

    /* y3 = x1^2 + (λ+1)*x3 */
    gf2_113_t x1_sq = gf2_sqr(&p->x);
    gf2_113_t lam_1 = gf2_add(&lam, &one);
    gf2_113_t y3 = gf2_mul(&lam_1, &x3);
    y3 = gf2_add(&y3, &x1_sq);

    ec_point_t r;
    r.x = x3; r.y = y3; r.is_inf = 0;
    return r;
}

/* ── Point addition with precomputed inverse (for Montgomery trick) ──
 * dx_inv = (x1 + x2)^(-1), already computed. */
static HD ec_point_t ec_add_with_inv(const ec_point_t *p, const ec_point_t *q,
                                      const gf2_113_t *dx_inv) {
    gf2_113_t dy = gf2_add(&p->y, &q->y);
    gf2_113_t lam = gf2_mul(&dy, dx_inv);

    gf2_113_t lam2 = gf2_sqr(&lam);
    gf2_113_t dx = gf2_add(&p->x, &q->x);
    gf2_113_t one = gf2_one();

    gf2_113_t x3 = gf2_add(&lam2, &lam);
    x3 = gf2_add(&x3, &dx);
    x3 = gf2_add(&x3, &one);

    gf2_113_t x1_x3 = gf2_add(&p->x, &x3);
    gf2_113_t y3 = gf2_mul(&lam, &x1_x3);
    y3 = gf2_add(&y3, &x3);
    y3 = gf2_add(&y3, &p->y);

    ec_point_t r;
    r.x = x3; r.y = y3; r.is_inf = 0;
    return r;
}

/* ── Scalar multiplication: k * P (double-and-add) ──
 * Used for initialization/verification only, NOT in the hot loop. */
static HD ec_point_t ec_mul(const scalar_t *k, const ec_point_t *p) {
    if (scalar_is_zero(k) || p->is_inf) return ec_inf();

    ec_point_t R = ec_inf();
    ec_point_t Q = *p;

    uint64_t klo = k->lo, khi = k->hi;
    for (int i = 0; i < 112; i++) {
        uint64_t bit;
        if (i < 64) bit = (klo >> i) & 1;
        else        bit = (khi >> (i - 64)) & 1;

        if (bit) {
            R = ec_add(&R, &Q);
        }
        Q = ec_dbl(&Q);
    }
    return R;
}

/* ── Frobenius endomorphism: φ(x,y) = (x², y²) ──
 * On a Koblitz curve over GF(2^m), squaring coordinates is an endomorphism. */
static HD ec_point_t ec_frobenius(const ec_point_t *p) {
    if (p->is_inf) return ec_inf();
    ec_point_t r;
    r.x = gf2_sqr(&p->x);
    r.y = gf2_sqr(&p->y);
    r.is_inf = 0;
    return r;
}

/* ── Canonicalization under Frobenius + negation ──
 * For Koblitz curves, the equivalence class of P under <φ, -1> has
 * up to 2*113 = 226 elements: φ^i(P) and φ^i(-P) for i=0..112.
 * The canonical representative is the one with the lexicographically
 * smallest x-coordinate.
 *
 * Since -P = (x, x+y) has the SAME x-coordinate as P,
 * we only need to compare the 113 Frobenius images of x.
 * Returns the canonical x and the index i of the Frobenius image used.
 * Also sets *negated if the negated point was needed (for coefficient adjustment). */
static HD gf2_113_t ec_canonicalize(const ec_point_t *p, uint32_t *frob_index,
                                     uint32_t *negated) {
    /* Start with current x as minimum */
    gf2_113_t min_x = p->x;
    *frob_index = 0;
    *negated = 0;

    /* Apply Frobenius repeatedly (x → x²) and track minimum */
    gf2_113_t cur_x = p->x;
    for (uint32_t i = 1; i < 113; i++) {
        cur_x = gf2_sqr(&cur_x);
        if (gf2_cmp(&cur_x, &min_x) < 0) {
            min_x = cur_x;
            *frob_index = i;
        }
    }

    /* Negation has same x, so no change to canonical x.
       We set negated=0 always; sign is resolved at solution time. */
    return min_x;
}

/* ── Verify point is on the curve y^2 + xy = x^3 + x^2 + 1 ── */
static HD int ec_on_curve(const ec_point_t *p) {
    if (p->is_inf) return 1;

    /* LHS: y^2 + xy */
    gf2_113_t y2 = gf2_sqr(&p->y);
    gf2_113_t xy = gf2_mul(&p->x, &p->y);
    gf2_113_t lhs = gf2_add(&y2, &xy);

    /* RHS: x^3 + x^2 + 1 */
    gf2_113_t x2 = gf2_sqr(&p->x);
    gf2_113_t x3 = gf2_mul(&x2, &p->x);
    gf2_113_t one = gf2_one();
    gf2_113_t rhs = gf2_add(&x3, &x2);
    rhs = gf2_add(&rhs, &one);

    return gf2_equal(&lhs, &rhs);
}

#endif /* EC_POINT_CUH */
