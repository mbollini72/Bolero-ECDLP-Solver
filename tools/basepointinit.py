#!/usr/bin/env python3
"""
basepointinit.py — Armadillo BasePoint Seed-to-Point Converter

Reimplements Armadillo's BasepointInit algorithm.
Given a 32-bit BaseP seed (from a certificate), generates the ECC base point
on the Koblitz curve y^2 + xy = x^3 + x^2 + 1 over GF(2^113).

Output: G.x and G.y in polynomial basis (hex), ready for the solver server.

PRNG NOTE: Armadillo's C code has `unsigned long a` but `mult(long p, long q)`
with signed parameters. For seeds > INT_MAX (0x7FFFFFFF), the implicit
unsigned->signed conversion causes different division results due to C's
truncation-toward-zero semantics for negative operands. This implementation
exactly replicates that behavior.

Usage:
    python basepointinit.py 0x13A01749
    python basepointinit.py 0x13A01749 0x3F32B665 0x5DA057AF
    python basepointinit.py --verify
"""
import sys
import argparse

# ================================================================
# PRNG — Armadillo's LCG (exact C behavior including signed overflow)
# ================================================================
# C code reference (keygen_random.cpp):
#   unsigned long a;  // state (unsigned)
#   unsigned long mult(long p, long q) {  // params are SIGNED long
#       unsigned long p1=p/m1, p0=p%m1, q1=q/m1, q0=q%m1;
#       return (((p0*q1+p1*q0)%m1)*m1+p0*q0)%m;
#   }
#   void InitRandomGenerator(unsigned long seed) { a = seed; }
#   unsigned long NextRandomRange(long range) {
#       a = (mult(a,b)+1) % m;
#       return ((a/m1)*range)/m1;
#   }
# Key: when a > INT_MAX, implicit cast to long gives negative value,
# and C integer division truncates toward zero for negative operands.
m_prng = 100000000
m1 = 10000
b_prng = 31415821
MASK32 = 0xFFFFFFFF

def _to_signed32(v):
    """Reinterpret unsigned 32-bit as signed 32-bit (C implicit cast)."""
    v = v & MASK32
    return v - 0x100000000 if v >= 0x80000000 else v

def _trunc_div(a, b):
    """C-style integer division (truncates toward zero, not floor)."""
    if (a < 0) != (b < 0) and a % b != 0:
        return a // b + 1
    return a // b

def _prng_mult(a_val, b_val):
    """Exact C mult() behavior: unsigned long args cast to signed long params."""
    p_s = _to_signed32(a_val)
    q_s = _to_signed32(b_val)
    # C signed division (truncation toward zero)
    p1_s = _trunc_div(p_s, m1)
    p0_s = p_s - p1_s * m1
    q1_s = _trunc_div(q_s, m1)
    q0_s = q_s - q1_s * m1
    # Back to unsigned 32-bit for multiplications
    p1 = p1_s & MASK32; p0 = p0_s & MASK32
    q1 = q1_s & MASK32; q0 = q0_s & MASK32
    sum_pq = (p0 * q1 + p1 * q0) & MASK32
    t = sum_pq % m1
    result = (t * m1 + p0 * q0) & MASK32
    return result % m_prng

class PRNG:
    def __init__(self, seed):
        self.a = seed & MASK32  # NO modulo reduction — matches C InitRandomGenerator

    def next_range(self, rng):
        self.a = (_prng_mult(self.a, b_prng) + 1) % m_prng
        return ((self.a // m1) * rng) // m1

    def next_number(self):
        n1 = self.next_range(256)
        n2 = self.next_range(256)
        n3 = self.next_range(256)
        n4 = self.next_range(256)
        return ((n1 << 24) | (n2 << 16) | (n3 << 8) | n4) & 0xFFFFFFFF

# ================================================================
# GF(2^113) arithmetic in polynomial basis
# Irreducible: x^113 + x^9 + 1
# ================================================================
m = 113
MASK113 = (1 << 113) - 1

def gf2_add(a, b): return a ^ b

def gf2_reduce(a):
    while a >> 113:
        hi = a >> 113
        a = (a & MASK113) ^ hi ^ (hi << 9)
        a &= (1 << 177) - 1
    return a & MASK113

def gf2_mul(a, b):
    result = 0; a, b = a & MASK113, b & MASK113
    while b:
        if b & 1: result ^= a
        b >>= 1; a <<= 1
    return gf2_reduce(result)

def gf2_sqr(a): return gf2_mul(a, a)

def gf2_pow(base, exp):
    result = 1; base = base & MASK113
    while exp > 0:
        if exp & 1: result = gf2_mul(result, base)
        base = gf2_sqr(base); exp >>= 1
    return result

def gf2_inv(a):
    if a == 0: return 0
    return gf2_pow(a, (1 << m) - 2)

def gf2_trace(a):
    t = a
    for _ in range(m - 1):
        a = gf2_sqr(a)
        t ^= a
    return t & 1

def gf2_halftrace(a):
    result = a
    a_sq = a
    for _ in range((m - 1) // 2):
        a_sq = gf2_sqr(gf2_sqr(a_sq))
        result ^= a_sq
    return result

def check_on_curve(x, y):
    if x == 0 and y == 0: return True
    lhs = gf2_add(gf2_sqr(y), gf2_mul(x, y))
    x2 = gf2_sqr(x); x3 = gf2_mul(x, x2)
    return lhs == gf2_add(gf2_add(x3, x2), 1)

# ================================================================
# Elliptic curve operations
# ================================================================
def ec_add(x1, y1, x2, y2):
    if x1 == 0 and y1 == 0: return x2, y2
    if x2 == 0 and y2 == 0: return x1, y1
    if x1 == x2:
        if y1 == gf2_add(x2, y2): return 0, 0
        if y1 == y2:
            if x1 == 0: return 0, 0
            lam = gf2_add(x1, gf2_mul(y1, gf2_inv(x1)))
            x3 = gf2_add(gf2_add(gf2_sqr(lam), lam), 1)
            y3 = gf2_add(gf2_add(gf2_sqr(x1), gf2_mul(lam, x3)), x3)
            return x3, y3
        return 0, 0
    lam = gf2_mul(gf2_add(y1, y2), gf2_inv(gf2_add(x1, x2)))
    x3 = gf2_add(gf2_add(gf2_add(gf2_add(gf2_sqr(lam), lam), x1), x2), 1)
    y3 = gf2_add(gf2_add(gf2_mul(lam, gf2_add(x1, x3)), x3), y1)
    return x3, y3

def ec_mul(k, x, y):
    rx, ry = 0, 0; qx, qy = x, y
    while k > 0:
        if k & 1: rx, ry = ec_add(rx, ry, qx, qy)
        qx, qy = ec_add(qx, qy, qx, qy); k >>= 1
    return rx, ry

def solve_y_poly(x):
    """Solve y^2 + xy = x^3 + x^2 + 1 in polynomial basis."""
    if x == 0: return None
    x2 = gf2_sqr(x)
    x3 = gf2_mul(x, x2)
    rhs = gf2_add(gf2_add(x3, x2), 1)
    x2_inv = gf2_inv(x2)
    c = gf2_mul(rhs, x2_inv)
    if gf2_trace(c) != 0: return None
    z = gf2_halftrace(c)
    if gf2_add(gf2_sqr(z), z) != c: return None
    y0 = gf2_mul(x, z)
    y1 = gf2_add(y0, x)
    return (y0, y1)

# ================================================================
# ONB2 <-> Polynomial basis conversion
# ================================================================
def gf226_mul(A, B):
    a1, b1 = A; a2, b2 = B
    return (gf2_mul(a1,a2)^gf2_mul(b1,b2), gf2_mul(a1,b2)^gf2_mul(b1,a2)^gf2_mul(b1,b2))

def gf226_sqr(A):
    a, b = A; a2, b2 = gf2_sqr(a), gf2_sqr(b)
    return (a2^b2, b2)

def gf226_pow(base, exp):
    result = (1, 0)
    while exp > 0:
        if exp & 1: result = gf226_mul(result, base)
        base = gf226_sqr(base); exp >>= 1
    return result

def build_conversion_matrices():
    """Build ONB2 <-> polynomial basis conversion matrices. Takes a few seconds."""
    print("  Building ONB2 conversion matrices...", flush=True)
    exp226 = ((1 << 226) - 1) // 227
    alpha = gf226_pow((2, 1), exp226)
    alpha84 = gf226_pow(alpha, 84)
    beta = alpha84[1]

    M_onb2_to_poly = []
    elem = beta
    for i in range(m):
        M_onb2_to_poly.append(elem)
        elem = gf2_sqr(elem)

    # Build inverse matrix
    aug = []
    for i in range(m):
        aug.append((M_onb2_to_poly[i], 1 << i))

    for col in range(m):
        pivot = -1
        for row in range(col, m):
            if (aug[row][0] >> col) & 1:
                pivot = row
                break
        if pivot < 0:
            print("  ERROR: matrix not invertible!")
            sys.exit(1)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(m):
            if row != col and (aug[row][0] >> col) & 1:
                aug[row] = (aug[row][0] ^ aug[col][0], aug[row][1] ^ aug[col][1])

    M_poly_to_onb2 = [aug[col][1] for col in range(m)]
    print("  Matrices ready.", flush=True)
    return M_onb2_to_poly, M_poly_to_onb2

def onb2_to_poly(val, M):
    result = 0
    for i in range(m):
        if (val >> i) & 1: result ^= M[i]
    return result

def poly_to_onb2(val, M_inv):
    result = 0
    for i in range(m):
        if (val >> i) & 1: result ^= M_inv[i]
    return result

def onb2_words_to_int(e):
    return (e[0] << 96) | (e[1] << 64) | (e[2] << 32) | e[3]

# ================================================================
# BasepointInit — the core algorithm
# ================================================================
def basepointinit(seed, M_onb2_to_poly, M_poly_to_onb2=None, verbose=False):
    """Generate base point from seed using Armadillo's algorithm.

    The C code's ECC_Quadratic (bit-serial solver in ONB2, starting z_0=0)
    may give a different root than Python's halftrace (polynomial basis).
    When M_poly_to_onb2 is provided, we detect and correct for this:
    compute halftrace z in poly basis, convert to ONB2, check bit 0.
    If z_onb2[bit0] = 1, swap the effective root.

    Returns (Gx_poly, Gy_poly) in polynomial basis, or None."""
    rng = PRNG(seed)

    # Step 1: Generate random field element in ONB2
    e = [0, 0, 0, 0]
    for i in range(4):
        e[i] = rng.next_number()
    e[0] &= 0x1FFFF  # 17 bits (113 bit field)

    original_root = e[3] & 1

    if verbose:
        print(f"  PRNG output: e=[0x{e[0]:05X}, 0x{e[1]:08X}, 0x{e[2]:08X}, 0x{e[3]:08X}]")
        print(f"  Original root select = {original_root}")

    # Step 2: Embed - increment e[3] until point is on curve
    attempt = 0
    while True:
        x_onb = onb2_words_to_int(e)
        x_poly = onb2_to_poly(x_onb, M_onb2_to_poly)
        sol = solve_y_poly(x_poly)
        if sol is not None:
            if verbose:
                print(f"  Found valid x at attempt {attempt}")
            break
        e[3] = (e[3] + 1) & 0xFFFFFFFF
        attempt += 1
        if attempt > 10000:
            print("  ERROR: too many attempts!")
            return None

    y0, y1 = sol

    # Step 3: Root swap detection
    # The C bit-serial solver (ECC_Quadratic) always starts with z_0=0 in ONB2.
    # Our halftrace in polynomial basis may give z with z_0=1 in ONB2,
    # which means the C solver gives the OTHER root of z^2+z=c.
    # In that case y[0] and y[1] are swapped between C and Python.
    effective_root = original_root
    if M_poly_to_onb2 is not None:
        x2 = gf2_sqr(x_poly)
        rhs = gf2_add(gf2_add(gf2_mul(x_poly, x2), x2), 1)  # x^3 + x^2 + 1
        c = gf2_mul(rhs, gf2_inv(x2))  # c = (x^3+x^2+1)/x^2
        z_ht = gf2_halftrace(c)
        z_onb2 = poly_to_onb2(z_ht, M_poly_to_onb2)
        swap = z_onb2 & 1
        if swap:
            effective_root = 1 - original_root
        if verbose:
            print(f"  Root swap detection: z_onb2 bit0={swap}, effective_root={effective_root}")

    # Step 4: Select root and double (cofactor clearing)
    for r in [0, 1]:
        y = y0 if r == 0 else y1
        gx, gy = ec_add(x_poly, y, x_poly, y)  # 2 * (x, y)
        if r == effective_root:
            primary = (gx, gy)
        if verbose:
            print(f"  Root {r}: 2*(x,y) = (0x{gx:029X}, 0x{gy:029X})")

    return primary

# ================================================================
# Main CLI
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Armadillo BasePoint Seed-to-Point Converter\n"
                    "Converts BaseP seeds from Armadillo certificates to base point coordinates\n"
                    "in polynomial basis (hex), ready for the ECDLP solver.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  basepointinit 0x13A01749              Convert a single seed
  basepointinit 0x13A01749 0x3F32B665   Convert multiple seeds
  basepointinit --verify                Run verification with known v9.64 parameters
  basepointinit --verbose 0x13A01749    Show intermediate computation steps"""
    )
    parser.add_argument("seeds", nargs="*", help="BaseP seed(s) in hex (e.g., 0x13A01749) or decimal")
    parser.add_argument("--verify", action="store_true", help="Verify with known v9.64 test parameters")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show intermediate steps")

    args = parser.parse_args()

    if not args.seeds and not args.verify:
        parser.print_help()
        print("\nError: provide at least one seed or use --verify")
        sys.exit(1)

    print("=" * 60)
    print("  Armadillo BasepointInit — Seed to Base Point Converter")
    print("  Curve: y^2 + xy = x^3 + x^2 + 1 over GF(2^113)")
    print("=" * 60)

    # Build conversion matrices (takes a few seconds)
    M_fwd, M_inv = build_conversion_matrices()

    # Verification mode
    if args.verify:
        V964_Gx_poly = 0x1C1A1BB26597755705B9D996CC209
        V964_Gy_poly = 0x7229DDE3CDDFAC01016B1E84D648

        print(f"\n  [VERIFY] BasepointInit(0x5DA057AF) — v9.64 known case")
        result = basepointinit(0x5DA057AF, M_fwd, M_inv, verbose=args.verbose)
        if result:
            gx, gy = result
            match = (gx == V964_Gx_poly and gy == V964_Gy_poly)
            print(f"  Result:   G.x = {gx:029X}")
            print(f"            G.y = {gy:029X}")
            print(f"  Expected: G.x = {V964_Gx_poly:029X}")
            print(f"            G.y = {V964_Gy_poly:029X}")
            if match:
                print("  STATUS: PASS [OK]")
            else:
                print("  STATUS: FAIL [MISMATCH]")
                sys.exit(1)

    # Process each seed
    for seed_str in args.seeds:
        try:
            seed = int(seed_str, 0)  # auto-detect hex/decimal
        except ValueError:
            print(f"\n  ERROR: invalid seed '{seed_str}' — use hex (0x...) or decimal")
            continue

        print(f"\n  BasepointInit(0x{seed:08X})")
        print(f"  {'-' * 50}")
        result = basepointinit(seed, M_fwd, M_inv, verbose=args.verbose)
        if result:
            gx, gy = result
            on_curve = check_on_curve(gx, gy)
            gx_onb2 = poly_to_onb2(gx, M_inv)
            gy_onb2 = poly_to_onb2(gy, M_inv)
            print(f"  G.x (poly) = 0x{gx:029X}")
            print(f"  G.y (poly) = 0x{gy:029X}")
            print(f"  G.x (ONB2) = 0x{gx_onb2:029X}")
            print(f"  G.y (ONB2) = 0x{gy_onb2:029X}")
            print(f"  On curve: {on_curve}")
            if not on_curve:
                print("  WARNING: point is NOT on the curve!")
        else:
            print("  ERROR: could not generate base point from this seed")

    print(f"\n{'=' * 60}")
    print("  Done. Use these G.x/G.y values with the solver server.")
    print("=" * 60)

if __name__ == "__main__":
    main()
