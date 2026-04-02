# CONTEXT DOCUMENT: GPU-Accelerated ECDLP Solver for Binary Koblitz Curve GF(2^113)

## 1. PROJECT OVERVIEW

Build a single-host, GPU-accelerated (CUDA) solver for the Elliptic Curve Discrete Logarithm Problem (ECDLP) on a 113-bit binary Koblitz curve. The solver uses Pollard's Rho algorithm with distinguished points, exploiting the Frobenius endomorphism and negation map for speedup. Target hardware: NVIDIA RTX 5090 (21,760 CUDA cores, Blackwell, boost 2.41 GHz, 32 GB GDDR7, 1792 GB/s bandwidth).

**Goal:** Given a base point G and a public point Q on the curve, find the scalar k such that Q = k·G.

## 2. MATHEMATICAL FOUNDATIONS

### 2.1 The Finite Field GF(2^113)

Elements are polynomials of degree ≤ 112 with coefficients in GF(2) = {0, 1}. An element fits in 113 bits (two 64-bit words, or four 32-bit words on GPU).

**Irreducible polynomial (reduction modulus):** f(x) = x^113 + x^9 + 1 (trinomial — very fast reduction).

**Storage:** Each field element = 128 bits (2 × uint64 on CPU, or 4 × uint32 on GPU). Only 113 bits are meaningful; top bits always zero.

**Field operations needed:**
- **Addition:** XOR of the two 128-bit representations. Trivial and fast.
- **Multiplication (carry-less):** Polynomial multiplication mod f(x). This is the critical bottleneck. On CPU, Intel CLMUL does 64×64 carry-less multiply in ~3 cycles. On GPU, no CLMUL exists — must emulate via comb method or bitsliced approach.
- **Squaring:** In GF(2^m), squaring is linear: insert a 0-bit between each original bit, then reduce. Very fast — can be done with a lookup table or bit-interleaving.
- **Reduction mod x^113+x^9+1:** After multiplication, result is up to 224 bits. To reduce: for each bit position i ≥ 113, XOR into positions i-113 and i-113+9 = i-104. Process from highest bit down. Very cheap (few shifts + XOR).
- **Inversion:** Use Itoh-Tsujii algorithm: a^(-1) = a^(2^113 - 2) computed via addition chain of repeated squarings and multiplications. For m=113 this requires about 9 multiplications + 112 squarings. Expensive — amortize via Montgomery trick.
- **Frobenius map (squaring):** φ(x,y) = (x², y²). In GF(2^m), squaring is a linear operation, essentially a bit-permutation (in polynomial basis). Precompute a squaring table.

### 2.2 The Koblitz Curve

Equation: y² + xy = x³ + Ax² + B over GF(2^113), where:
- **A = 1** (Koblitz curve with a=1)
- **B = 1** (always 1 for Koblitz curves)
- This is the curve y² + xy = x³ + x² + 1

The curve order: #E = 2 × n, where the large prime order subgroup has:
**n = 5192296858534827627896703833467507** (112 bits, prime)

This is the order used by Armadillo Level 10 (ECDSA-113).

**Cofactor h = 2** (so the full group has order 2n).

### 2.3 Armadillo-Specific Parameters (Armadillo v9.64 Public cert)

Armadillo stores curve points in **Optimal Normal Base Type 2 (ONB2)**. For computation, we convert to polynomial basis mod x^113+x^9+1.

```
BasepointInit seed: 1570789295 (0x5DA057AF)

--- ONB2 representation ---
Base.X  : 4089747062247003654720736468506441
Base.Y  : 10111618751385367037406972360317044
Pub.X   : 2127081270816270912006137526418476
Pub.Y   : 7206819234412870204027887633390168

--- Polynomial basis (mod x^113+x^9+1) — hex ---
Base.X  : 0x1C1A1BB26597755705B9D996CC209
Base.Y  : 0x7229DDE3CDDFAC01016B1E84D648
Pub.X   : 0x4CA5BE7E12F5B8C8CAA93744E99
Pub.Y   : 0x788BCC901CC832FAA020610A14EB
```

**Secret (already solved by contextrax for Armadillo itself):** 1984557253727814641989266002264698

Verification: Pub = Secret × Base

### 2.4 ONB2 → Polynomial Basis Conversion

Armadillo uses ONB2 internally. The conversion procedure:
1. Construct the change-of-basis matrix B = [1, β, β², ..., β^(m-1)] where β is the normal basis element.
2. Find a root r of x^113+x^9+1 in the normal basis field (use Sage/Magma).
3. Convert coordinates: poly_repr = ONB2_repr × M, where M is the 113×113 conversion matrix over GF(2).

For our polynomial basis solver, we work entirely in poly basis. The conversion is a one-time preprocessing step for the input parameters.

## 3. POLLARD'S RHO ALGORITHM

### 3.1 Core Idea

Find k such that Q = kG by random walk on the curve. Generate a pseudo-random walk sequence: R_i = a_i·G + b_i·Q. If two walk points collide R_i = R_j, then a_i·G + b_i·Q = a_j·G + b_j·Q, so k = (a_i - a_j)/(b_j - b_i) mod n.

### 3.2 Partitioned Random Walk (r-Adding Walk)

Define r partitions of the group (typically r = 16 or 32 based on low bits of x-coordinate). For each partition p, precompute:
- S_p = c_p·G + d_p·Q (random combination)

Walk step: Given current point R with coefficients (a, b):
- Determine partition p from R.x (e.g., p = R.x mod r)
- R_new = R + S_p
- a_new = a + c_p mod n
- b_new = b + d_p mod n

This is the "adding walk" (r-adding walk) — preferred over the original Pollard multiplying walk for parallelism.

### 3.3 Distinguished Points

Instead of storing all points (impossible), only store "distinguished points" — those whose x-coordinate satisfies a property, e.g., the lowest d bits are all zero.

**For GPU single-host:** Use criterion: low d bits of x-coordinate in poly basis == 0. Choose d to balance:
- Expected walk length before finding a DP: 2^d iterations
- Number of DPs needed to find collision: ~sqrt(n / (2·113)) / 2^d ≈ 2^(52-d) points
- Memory: ~2^(52-d) × (entry_size) bytes

**Recommended d for RTX 5090 with 32GB RAM:** d = 25 gives ~2^27 ≈ 134M distinguished points needed, each entry ~48 bytes → ~6.4 GB. Conservative and fits well.

contextrax used Hamming weight criterion with expected 2^25 iterations between DPs, collected ~11.4M points, using 348 MB for offline resolution. His choice was tuned for a distributed setting with limited server RAM.

### 3.4 Frobenius Endomorphism Speedup

On a Koblitz curve over GF(2^m), the Frobenius map φ: (x,y) → (x², y²) is an endomorphism satisfying φ²(P) + 2P = μ·φ(P), where μ = (-1)^(1-a). For a=1, μ = 1, so φ² - φ + 2 = 0 in End(E).

This means φ(P) is "free" to compute (just squaring coordinates, no point multiplication). We define equivalence classes: P ~ φ^i(P) for i = 0, ..., m-1 (and their negations). Each class has up to 2m elements (m from Frobenius, 2 from negation).

**Effective group size reduction:** Instead of searching in a group of order n, we search in n/(2m) = n/226 equivalence classes. The expected iteration count drops from sqrt(π·n/2) to sqrt(π·n/(2·2m)) ≈ **2^52 iterations** (down from 2^56).

**Implementation strategy (simplified, recommended):**
- Run a normal r-adding walk without per-step canonicalization.
- When a distinguished point is found, canonicalize it: compute all φ^i(P) and -φ^i(P) for i=0..112, pick the lexicographically smallest x-coordinate as canonical representative.
- Store the canonical x with the walk coefficients (a, b) and the Frobenius index used.
- Two DPs from different walks that canonicalize to the same x yield a collision.
- This adds cost only at DP discovery (every ~2^d steps). Canonicalization costs 113 squarings (cheap) + comparisons — negligible.

### 3.5 Negation Map

For the curve y² + xy = x³ + ax² + 1, the negation of (x, y) is (x, x+y). Note: **-P has the same x-coordinate as P!** So we can define equivalence: P ~ -P (they share the same x). This halves the search space.

**Implementation:** Use only the x-coordinate to identify points during the walk. When storing DPs, store the x-coordinate and the accumulated (a, b) coefficients. When checking collisions, match on x-coordinate only. If R_i and R_j share the same x, either R_i = R_j or R_i = -R_j; both cases yield a solvable linear equation for k.

**Warning — Fruitless cycles:** The negation map can cause short cycles where the walk oscillates. Detection: monitor walk length between DPs; if a worm hasn't produced a DP in much longer than expected (e.g., 4×2^d steps), restart it with a new random starting point. contextrax used a threshold of 256 steps to detect small cycles.

### 3.6 Montgomery Trick (Batched Inversions)

Point addition in affine coordinates requires a field inversion per addition. Inversion is ~100x more expensive than multiplication in GF(2^113).

**Montgomery's trick:** To invert N values a_1, ..., a_N simultaneously:
1. Compute prefix products: c_1 = a_1, c_i = c_{i-1} · a_i
2. Invert only c_N (single inversion via Itoh-Tsujii)
3. Back-propagate: for i = N..2: a_i^(-1) = c_{i-1} · c_N^(-1); c_N^(-1) = c_N^(-1) · a_i

Cost: 1 inversion + 3(N-1) multiplications, amortized to ~3 multiplications per inversion.

**For GPU:** Perfect fit. Each CUDA thread block handles a batch of worms. Within a block, use shared memory for the Montgomery trick prefix/suffix products.

**On RTX 5090:** Suggested batch size per block: 256 worms per block. Total concurrent worms: 65,536 – 131,072.

## 4. CUDA IMPLEMENTATION ARCHITECTURE

### 4.1 Data Representation on GPU

```c
// GF(2^113) element: 113 bits stored in 4 × uint32
typedef struct {
    uint32_t w[4]; // w[0] = bits 0-31, w[1] = 32-63, w[2] = 64-95, w[3] = bits 96-112
} gf2_113_t;

// Elliptic curve point (affine)
typedef struct {
    gf2_113_t x;
    gf2_113_t y;
} ec_point_t;

// Walk state for one worm
typedef struct {
    ec_point_t R;          // Current point on curve
    uint64_t a_lo, a_hi;   // Coefficient a (mod n, 112-bit)
    uint64_t b_lo, b_hi;   // Coefficient b (mod n, 112-bit)
    uint64_t steps;         // Step counter (for fruitless cycle detection)
} worm_state_t;

// Distinguished point record (written to output buffer)
typedef struct {
    gf2_113_t canon_x;     // Canonical x-coordinate (after Frobenius+negation)
    uint64_t a_lo, a_hi;   // Walk coefficients
    uint64_t b_lo, b_hi;
    uint32_t frob_index;   // Which Frobenius image was canonical
    uint32_t negated;      // Was negation applied for canonical form
} dp_record_t;
```

### 4.2 GF(2^113) Multiplication on GPU (Comb Method, w=4)

Since GPU lacks CLMUL, use the "comb" method with window w=4:

1. **Precompute:** For one operand B, build table T[0..15] where T[i] = i·B in GF(2)[x] (no reduction yet). T[0]=0, T[1]=B, T[2]=B<<1, T[3]=T[2]^T[1], ... This is polynomial scaling by a 4-bit value.
2. **Accumulate:** Process operand A in 4-bit nibbles (from MSB to LSB):
   - For each nibble position j:
     - Extract 4-bit nibble from A
     - XOR T[nibble] into accumulator (shifted to correct position)
3. **Reduce** the 226-bit result mod x^113+x^9+1.

**Shared memory usage:** Store T[16] in shared memory (16 × 16 bytes = 256 bytes). Each thread in the block can access its own table or share tables across the block depending on the strategy.

**Estimated cost:** ~200-400 GPU clock cycles per multiplication.

### 4.3 GF(2^113) Squaring on GPU

Squaring in GF(2^m): insert a zero bit between each bit of input (bit interleaving), then reduce mod f(x).

Use a nibble lookup table (16 entries, constant memory): nibble value → interleaved byte.

After interleaving 113 bits → 226 bits, reduce mod x^113+x^9+1.

**Cost:** ~20-30 cycles. Very fast.

### 4.4 GF(2^113) Reduction mod x^113+x^9+1

Given a product in 8 × uint32 (256 bits, top bits zero after 226-bit multiply):

The key insight: for any bit at position i ≥ 113, it folds down as:
- x^i ≡ x^(i-113) + x^(i-104) (mod f)

Process from highest word downward, folding high bits into low bits with two shifted XOR operations per word. Fully unrollable, no branches, no memory access.

**Cost:** ~15-20 cycles.

### 4.5 GF(2^113) Inversion (Itoh-Tsujii)

Compute a^(-1) = a^(2^113 - 2) using an addition chain.

For m=113: 2^113 - 2 = 2·(2^112 - 1). The chain for 2^112 - 1 can be built as:
```
r1  = a^(2^1 - 1)    = a                           [given]
r2  = a^(2^2 - 1)    = r1^(2^1) · r1               [1 sq chain + 1 mul]
r4  = a^(2^4 - 1)    = r2^(2^2) · r2               [2 sq + 1 mul]
r8  = a^(2^8 - 1)    = r4^(2^4) · r4               [4 sq + 1 mul]
r16 = a^(2^16 - 1)   = r8^(2^8) · r8               [8 sq + 1 mul]
r32 = a^(2^32 - 1)   = r16^(2^16) · r16            [16 sq + 1 mul]
r56 = a^(2^56 - 1)   = r32^(2^24) · r24            [need r24 or chain differently]
r112= a^(2^112 - 1)  = r56^(2^56) · r56            [56 sq + 1 mul]
```

More precisely, use the addition chain for 112:
112 = 64 + 32 + 16 → compute via binary method.

Total: ~9-10 multiplications + 112 squarings ≈ **10 muls + 112 sqrs**.

Since inversion is expensive and we use Montgomery trick, we only do ~1 inversion per 256 worms per step.

### 4.6 Point Addition on Koblitz Curve (Affine)

For curve y² + xy = x³ + x² + 1 over GF(2^113):

**Addition** P1=(x1,y1) + P2=(x2,y2), where x1 ≠ x2:
```
λ  = (y1 + y2) · (x1 + x2)^(-1)
x3 = λ² + λ + x1 + x2 + 1          (a=1 for our curve)
y3 = λ · (x1 + x3) + x3 + y1
```

**Doubling** 2·P1=(x1,y1):
```
λ  = x1 + y1 · x1^(-1)
x3 = λ² + λ + 1                      (a=1)
y3 = x1² + (λ + 1) · x3
```

With Montgomery trick, the inversion in addition is batched. Per addition (amortized):
**~5 multiplications + 1 squaring + XORs.**

### 4.7 Kernel Architecture

```
CUDA Kernel: pollard_rho_walk(
    worm_state_t *worms,       // [num_worms] in global memory
    walk_point_t *walk_table,  // [r] precomputed S_p points + coefficients
    dp_record_t  *dp_output,   // output buffer for distinguished points
    uint32_t     *dp_count,    // atomic counter for DPs found
    int           num_worms,
    int           steps_per_launch,
    uint32_t      dp_mask      // mask for DP check: (x.w[0] & dp_mask) == 0
)

For each step in steps_per_launch:

    Phase 1 — Compute denominators:
        Each thread i: denom[i] = worm[i].R.x ^ walk_table[partition].x

    Phase 2 — Montgomery batch inversion (shared memory, within block):
        prefix[0] = denom[threadIdx.x=0]
        prefix[j] = prefix[j-1] * denom[j]       for j = 1..blockDim-1
        inv_all = itoh_tsujii_inv(prefix[blockDim-1])
        suffix back-propagation to get each denom[j]^(-1)

    Phase 3 — Complete point additions:
        lambda = (y1 ^ y2) * inv_denom
        x3 = lambda^2 ^ lambda ^ x1 ^ x2 ^ 1
        y3 = lambda * (x1 ^ x3) ^ x3 ^ y1
        Update worm R, a, b coefficients

    Phase 4 — Distinguished point check + output:
        If (x3.w[0] & dp_mask) == 0:
            Canonicalize: compute Frobenius images, find minimum x
            Atomically write dp_record to dp_output buffer
            Reset worm with new random start

    Phase 5 — Fruitless cycle check:
        worm[i].steps++
        If steps > CYCLE_THRESHOLD (e.g., 4 * 2^d):
            Reset worm with new random start
```

### 4.8 Suggested Launch Configuration

- **Block size:** 256 threads
- **Grid size:** 256–512 blocks (65K–131K total worms)
- **Steps per kernel launch:** 1,000–10,000 (tune for responsiveness vs. overhead)
- **Shared memory per block:** ~16KB (for Montgomery prefix products: 256 × 16 bytes × 4 arrays)
- **DP output buffer:** Pre-allocate for ~100K DPs between host reads

### 4.9 Host-Side Logic

```
Main loop:
    1. Launch GPU kernel (N steps)
    2. Async copy dp_output buffer to host
    3. For each new DP:
       a. Look up canonical_x in hash table
       b. If found → COLLISION → extract solution
       c. Else → insert into hash table
    4. Print progress: speed, DP count, iteration count, probability
    5. Periodically save state to disk (worm states + hash table)
    6. Repeat until collision found
```

**Hash table:** Use open-addressing hash table keyed on canonical x (128 bits). Value: (a, b, frob_index, negated). At d=25, expect ~2^27 entries × 48 bytes ≈ 6.4 GB in host RAM.

**Solution extraction:** When collision found between (a1, b1) and (a2, b2):
```
k = (a1 - a2) * inverse(b2 - b1, n) mod n
Verify: k * G == Q
```
If verification fails (due to Frobenius/negation adjustments), adjust using the stored frob_index and negated flags. The relationship is: if the canonical form used φ^j and possibly negation, the actual coefficients need corresponding adjustment in the τ-adic representation.

## 5. PERFORMANCE ESTIMATES

### 5.1 CPU Reference (contextrax's solver v1.47)

| CPU | Cores/Threads | Speed |
|-----|---------------|-------|
| Core i7-6700 @ 3.4 GHz | 4C/8T | 52M iter/s |
| Core i5-4590 @ 3.3 GHz | 4C/4T | 31M iter/s |
| Core i5-4250U @ 1.3 GHz | 2C/4T | 14M iter/s |

### 5.2 RTX 5090 GPU Estimates

| Scenario | Speed | Time for 2^52 iter | Time for 50% prob |
|----------|-------|---------------------|---------------------|
| Pessimistic | 12G/s | ~4.3 days | ~3 days |
| Realistic | 22G/s | ~2.4 days | ~1.7 days |
| Optimistic | 40G/s | ~1.3 days | ~22 hours |

### 5.3 Probability Model

Probability of solution after I iterations (with Frobenius+negation, effective group size n_eff = n/(2·113)):

```
P(I) = 1 - exp(-I² / (2 · n_eff))
```

| Iterations | Probability |
|-----------|-------------|
| 2^51 | ~18% |
| 2^52 | ~36% |
| 2^52.5 | ~56% |
| 2^53 | ~83% |

contextrax solved at ~2^52.75 iterations (probability 71.2%) for the Armadillo v9.64 attack.

## 6. TEST CURVE (for development and verification)

contextrax provided a test configuration with A=0:
- **Curve:** y² + xy = x³ + 1 over GF(2^113) mod x^113+x^9+1
- **Full curve order:** 0x2000000000000000480DCA1242B1C
- **Factored:** 2² × 0x18B9 × 0x1A89A0F × 0x31F1F2A998BD31AF391
- **Test subgroup base point order:** 0x31F1F2A998BD31AF391 (74 bits)
- **Frobenius classes:** All subgroups maintain factor 113×2, typical for Koblitz

This 74-bit subgroup is ideal for development testing: ECDLP should solve in ~2^37 iterations with Frobenius+negation speedup, taking seconds on GPU.

Found by: `schoof2.exe 0 1 113 9` from the MIRACL library.

## 7. IMPLEMENTATION ROADMAP

### Phase 1: GF(2^113) Arithmetic Library (CUDA)
- [ ] Element representation (4 × uint32)
- [ ] Addition (XOR)
- [ ] Multiplication (comb method w=4, shared memory LUT)
- [ ] Squaring (bit-interleave + reduce)
- [ ] Reduction mod x^113+x^9+1
- [ ] Inversion (Itoh-Tsujii addition chain for 2^113-2)
- [ ] Test vectors and verification against known results

### Phase 2: Elliptic Curve Operations
- [ ] Point addition (affine, for binary curve y²+xy=x³+ax²+1)
- [ ] Point doubling (affine)
- [ ] Scalar multiplication (double-and-add, for verification only)
- [ ] Frobenius map φ(x,y) = (x², y²)
- [ ] Point negation: -(x,y) = (x, x+y)
- [ ] Canonicalization (find min representative under Frobenius+negation)
- [ ] Verification: Pub = Secret × Base with known Armadillo values

### Phase 3: Pollard's Rho Walker
- [ ] Walk table generation (r precomputed random S_p = c_p·G + d_p·Q)
- [ ] Single-step walk function with partition selection
- [ ] Distinguished point detection (low-bit mask)
- [ ] Worm state management (init, restart)
- [ ] Fruitless cycle detection + restart

### Phase 4: GPU Kernel
- [ ] Montgomery batch inversion in shared memory
- [ ] Main walk kernel (all phases integrated)
- [ ] DP output buffer (GPU → host async transfer)
- [ ] Multi-step kernel (inner loop to reduce launch overhead)
- [ ] Occupancy tuning

### Phase 5: Host Controller
- [ ] Hash table for distinguished points (open-addressing, 128-bit key)
- [ ] Collision detection logic
- [ ] Solution extraction: k = (a1-a2)·(b2-b1)^(-1) mod n
- [ ] Frobenius/negation coefficient adjustment at solution time
- [ ] Progress reporting (iter count, DP count, speed, probability %)
- [ ] Save/restore state to disk (checkpointing)

### Phase 6: Testing & Optimization
- [ ] Unit tests for all GF(2^113) operations
- [ ] End-to-end test on 74-bit test curve (should solve in seconds)
- [ ] Benchmark: measure GF(2^113) mul throughput on GPU
- [ ] Profile: kernel occupancy, shared memory pressure, register usage
- [ ] Tune: block size, grid size, steps per launch, DP threshold d, walk table size r

## 8. KEY REFERENCES

- Pollard's Rho for ECDLP: Handbook of Elliptic and Hyperelliptic Curve Cryptography
- Frobenius endomorphism on Koblitz curves: Gallant-Lambert-Vanstone, Wiener-Zuccherato
- FPGA attack on sect113r1/sect113r2: https://eprint.iacr.org/2014/368.pdf
- ECC2K-130 challenge and GPU approaches: Certicom ECC challenges
- Montgomery trick: Peter Montgomery, "Speeding the Pollard methods" (1987)
- Itoh-Tsujii inversion: "A fast algorithm for computing multiplicative inverses in GF(2^m)" (1988)
- Comb method for binary polynomial multiplication: López-Dahab
- Armadillo Key Tool (AKT): https://github.com/mrexodia/akt
- contextrax's ECC Source v1.00: shared on exetools forum, "Reversing Software" section (C with XMM intrinsics)

## 9. BUILD & DEPENDENCIES

- **CUDA Toolkit** ≥ 12.x (for Blackwell/sm_100 support)
- **Compiler:** nvcc + host compiler (gcc/MSVC)
- **No external crypto libraries needed** — all field/curve arithmetic implemented from scratch
- **Host:** C/C++ with standard library for hash table, file I/O, timing
- **OS:** Linux recommended (Windows possible with minor adjustments)
