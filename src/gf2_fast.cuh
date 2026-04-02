/* ============================================================
 * gf2_fast.cuh — Optimized GF(2^113) arithmetic using uint64
 *
 * Element stored as 2 × uint64:  lo = bits 0-63, hi = bits 64-112
 * Only 113 bits are meaningful; hi uses bits 0-48.
 *
 * Reduction polynomial: x^113 + x^9 + 1
 * ============================================================ */
#ifndef GF2_FAST_CUH
#define GF2_FAST_CUH

#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#define DI __device__ __forceinline__
#else
#define HD
#define DI inline
#endif

/* ── Field element: 113 bits in 2 × uint64 ── */
typedef struct {
    uint64_t lo;  /* bits 0-63 */
    uint64_t hi;  /* bits 64-112 (top 15 bits unused) */
} fe_t;

#define FE_HI_MASK 0x0001FFFFFFFFFFFFULL  /* 49 bits valid in hi */

static HD fe_t fe_make(uint64_t lo, uint64_t hi) {
    fe_t r; r.lo = lo; r.hi = hi & FE_HI_MASK; return r;
}

#define FE_ZERO fe_make(0, 0)
#define FE_ONE  fe_make(1, 0)

/* ── Basic operations ── */
static HD fe_t fe_add(fe_t a, fe_t b) {
    return fe_make(a.lo ^ b.lo, a.hi ^ b.hi);
}

static HD int fe_is_zero(fe_t a) {
    return (a.lo | a.hi) == 0;
}

static HD int fe_equal(fe_t a, fe_t b) {
    return (a.lo == b.lo) && (a.hi == b.hi);
}

/* Compare for canonicalization (hi first, then lo) */
static HD int fe_cmp(fe_t a, fe_t b) {
    if (a.hi < b.hi) return -1;
    if (a.hi > b.hi) return  1;
    if (a.lo < b.lo) return -1;
    if (a.lo > b.lo) return  1;
    return 0;
}

/* ── Reduction: reduce 226-bit product to 113 bits ── */
static HD fe_t fe_reduce(uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3) {
    uint64_t ov_lo = (r1 >> 49) | (r2 << 15);
    uint64_t ov_hi = (r2 >> 49) | (r3 << 15);
    r0 ^= ov_lo;
    r1  = (r1 & FE_HI_MASK) ^ ov_hi;
    r0 ^= (ov_lo << 9);
    r1 ^= (ov_lo >> 55) | (ov_hi << 9);
    uint64_t ov2 = r1 >> 49;
    r0 ^= ov2;
    r0 ^= (ov2 << 9);
    r1 &= FE_HI_MASK;
    return fe_make(r0, r1);
}

/* ── Bit-interleave: spread 32 bits into even positions of 64 bits ── */
static HD uint64_t interleave32(uint32_t x) {
    uint64_t v = x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFULL;
    v = (v | (v <<  8)) & 0x00FF00FF00FF00FFULL;
    v = (v | (v <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    v = (v | (v <<  2)) & 0x3333333333333333ULL;
    v = (v | (v <<  1)) & 0x5555555555555555ULL;
    return v;
}

/* ── Squaring (bit-interleave + reduce) ── */
static HD fe_t fe_sqr(fe_t a) {
    uint64_t r0 = interleave32((uint32_t)(a.lo));
    uint64_t r1 = interleave32((uint32_t)(a.lo >> 32));
    uint64_t r2 = interleave32((uint32_t)(a.hi));
    uint64_t r3 = interleave32((uint32_t)(a.hi >> 32));
    return fe_reduce(r0, r1, r2, r3);
}

/* ── Multiplication (comb w=4, table-free: on-the-fly XOR) ──
 *
 * Instead of precomputing a 16-entry table (which eats 64 registers!),
 * we compute each table entry on-the-fly using 4 conditional XORs.
 * The GPU converts these to predicated instructions — no branches, no table.
 * Saves ~48 registers → dramatically higher occupancy on Blackwell.
 */
static HD fe_t fe_mul(fe_t a, fe_t b) {
    /* Precompute only b<<1, b<<2, b<<3 (6 regs instead of 32) */
    uint64_t b1lo = b.lo << 1;
    uint64_t b1hi = (b.hi << 1) | (b.lo >> 63);
    uint64_t b2lo = b.lo << 2;
    uint64_t b2hi = (b.hi << 2) | (b.lo >> 62);
    uint64_t b3lo = b.lo << 3;
    uint64_t b3hi = (b.hi << 3) | (b.lo >> 61);

    uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;

    /* Process a.hi: bits 48 down to 0, step 4 (13 iterations) */
    for (int i = 48; i >= 0; i -= 4) {
        r3 = (r3 << 4) | (r2 >> 60);
        r2 = (r2 << 4) | (r1 >> 60);
        r1 = (r1 << 4) | (r0 >> 60);
        r0 = r0 << 4;
        int sel = (int)((a.hi >> i) & 0xF);
        if (sel & 1) { r0 ^= b.lo;  r1 ^= b.hi; }
        if (sel & 2) { r0 ^= b1lo;  r1 ^= b1hi; }
        if (sel & 4) { r0 ^= b2lo;  r1 ^= b2hi; }
        if (sel & 8) { r0 ^= b3lo;  r1 ^= b3hi; }
    }

    /* Process a.lo: bits 60 down to 0, step 4 (16 iterations) */
    for (int i = 60; i >= 0; i -= 4) {
        r3 = (r3 << 4) | (r2 >> 60);
        r2 = (r2 << 4) | (r1 >> 60);
        r1 = (r1 << 4) | (r0 >> 60);
        r0 = r0 << 4;
        int sel = (int)((a.lo >> i) & 0xF);
        if (sel & 1) { r0 ^= b.lo;  r1 ^= b.hi; }
        if (sel & 2) { r0 ^= b1lo;  r1 ^= b1hi; }
        if (sel & 4) { r0 ^= b2lo;  r1 ^= b2hi; }
        if (sel & 8) { r0 ^= b3lo;  r1 ^= b3hi; }
    }
    return fe_reduce(r0, r1, r2, r3);
}

/* ── Frobenius chain: a^(2^k) ── */
static HD fe_t fe_sqr_k(fe_t a, int k) {
    for (int i = 0; i < k; i++) a = fe_sqr(a);
    return a;
}

/* ── Inversion via Itoh-Tsujii (addition chain for 112) ── */
static HD fe_t fe_inv(fe_t a) {
    if (fe_is_zero(a)) return a;
    fe_t r1 = a;
    fe_t r2 = fe_mul(fe_sqr(r1), r1);
    fe_t r4 = fe_mul(fe_sqr_k(r2, 2), r2);
    fe_t r8 = fe_mul(fe_sqr_k(r4, 4), r4);
    fe_t r16 = fe_mul(fe_sqr_k(r8, 8), r8);
    fe_t r12 = fe_mul(fe_sqr_k(r8, 4), r4);
    fe_t r28 = fe_mul(fe_sqr_k(r16, 12), r12);
    fe_t r56 = fe_mul(fe_sqr_k(r28, 28), r28);
    fe_t r112 = fe_mul(fe_sqr_k(r56, 56), r56);
    return fe_sqr(r112);
}

/* ── Parse from hex string ── */
static HD fe_t fe_from_hex(const char *hex) {
    fe_t r; r.lo = 0; r.hi = 0;
    if (hex[0]=='0' && (hex[1]=='x'||hex[1]=='X')) hex += 2;
    int len = 0; while (hex[len]) len++;
    int bit_pos = 0;
    for (int i = len - 1; i >= 0 && bit_pos < 113; i--) {
        char c = hex[i]; uint64_t nib;
        if (c >= '0' && c <= '9')      nib = c - '0';
        else if (c >= 'a' && c <= 'f') nib = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') nib = c - 'A' + 10;
        else continue;
        if (bit_pos < 64) r.lo |= (nib << bit_pos);
        else              r.hi |= (nib << (bit_pos - 64));
        if (bit_pos < 64 && bit_pos + 4 > 64)
            r.hi |= (nib >> (64 - bit_pos));
        bit_pos += 4;
    }
    r.hi &= FE_HI_MASK;
    return r;
}

/* ── Print ── */
#include <stdio.h>
static inline void fe_print(const char *label, fe_t a) {
    printf("%s: 0x%013llX%016llX\n", label,
           (unsigned long long)a.hi, (unsigned long long)a.lo);
}

#endif /* GF2_FAST_CUH */
