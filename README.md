<p align="center">
  <img src="bolero-logo.svg" alt="Bolero Logo" width="256"/>
</p>

# Bolero — GPU-Accelerated ECDLP Solver

A high-performance CUDA solver for the Elliptic Curve Discrete Logarithm Problem (ECDLP) on binary Koblitz curves over GF(2^113), with distributed coordination server.

## Features

- **GPU-native**: Pure CUDA implementation, ~600M iterations/s per RTX 5090
- **Frobenius endomorphism**: 113x orbit compression via canonical lifting
- **Negation map**: 2x symmetry reduction with full DP canonicalization
- **Brent's cycle detection**: Eliminates fruitless self-cycles
- **Distinguished Points**: Distributed collision search with configurable DP bits
- **Coordination server**: Python/FastAPI server with real-time dashboard, collision resolution, walk table management
- **Preflight verification**: 12-point automated checks (geometry + collision resolver)

## Architecture

- **Curve**: y^2 + xy = x^3 + x^2 + 1 over GF(2^113), irreducible x^113 + x^9 + 1
- **Coordinates**: Lopez-Dahab projective, per-step Itoh-Tsujii affine normalization
- **Field arithmetic**: Table-free `fe_mul` (on-the-fly XOR), 0 register spills
- **Walk table**: 32 entries in `__constant__` memory (2 KB), SHA256-bound to project
- **DP canonicalization**: Full Frobenius + negation at storage time (v2.3.8)
- **Effective group size**: N_eff = ORDER / 226 (Frobenius 113x + negation 2x)

## Prerequisites

- **CUDA Toolkit** 12.0+ (13.2 recommended for sm_120 / RTX 50xx)
- **MSVC** (Visual Studio 2022 Build Tools)
- **Python** 3.10+ (for server)
- **NVIDIA GPU** with Compute Capability 8.6+ (RTX 30xx/40xx/50xx)

## Quick Start

### 1. Build the solver

```bat
cd build
build_cuda.bat
```

### 2. Start the server

```bash
cd distributed
pip install -r requirements.txt
python server.py --cert-file your_cert.json --codename MyTarget --port 32754
```

### 3. Generate certificate parameters

```bash
cd tools
python akt_to_solver.py your_cert.akt --output-cert cert.json --test
```

This runs the 12-point preflight verification (6 geometry + 6 collision resolver checks).

### 4. Run the solver

```bat
solver_fast.exe --server localhost:32754 --worker-name Worker1
```

The solver connects to the server, downloads the walk table, and begins the collision search. Multiple workers can connect to the same server.

### 5. Monitor progress

Open `http://localhost:32754/` in your browser for the real-time dashboard.

## Project Structure

```
src/                    CUDA solver source
  solver_fast.cu        Main solver (distributed + standalone)
  gf2_fast.cuh          GF(2^113) field arithmetic
  ec_fast.cuh           Elliptic curve operations
  ec_point.cuh          Point structures
  http_client.h         HTTP client for server communication
  pollard_rho.cuh       Pollard's rho algorithm

distributed/            Coordination server
  server.py             FastAPI server with dashboard
  requirements.txt      Python dependencies

tools/                  Certificate extraction & verification
  akt_to_solver.py      AKT log to solver parameter converter + preflight
  basepointinit.py      ONB2/polynomial basis conversion

tests/                  Unit tests
  test_solver_core.c    82 tests (math, EC, Frobenius, collision, etc.)
  test_dp_buffer.c      17 tests (DP buffer correctness)
  build_tests.bat       Build and run all tests

build/                  Build scripts
  build_cuda.bat        CUDA 13.2 multi-arch build

docs/                   Documentation
  ECDLP_GPU_Solver_Context.md   Mathematical context
  GivCurve_Test_Report.md       Test report / technical paper
  Server.API.Reference.md       Server API reference
```

## Performance

| GPU | Speed | DP Rate (dp_bits=25) |
|-----|-------|---------------------|
| RTX 5090 | ~600 M iter/s | ~18 DP/s |
| RTX 4090 | ~400 M iter/s | ~12 DP/s |
| RTX 4070 Ti | ~250 M iter/s | ~7 DP/s |

Expected time to 50% collision probability on GF(2^113) Koblitz curve:
- 1x RTX 5090: ~84 days
- 4x RTX 5090: ~21 days

## How It Works

The solver uses Pollard's Rho algorithm with Distinguished Points (DP) for distributed collision search on a binary Koblitz curve. Each GPU runs ~170K concurrent random walks. When a walk reaches a Distinguished Point (low bits of x-coordinate are zero), the DP is sent to the coordination server.

The server stores DPs in a 28 GB hash table. When two DPs with the same canonical x-coordinate but different walk coefficients (a, b) are found, the server computes the discrete logarithm: k = (a1 - a2) / (b2 - b1) mod ORDER.

Key innovation (v2.3.8): Full Frobenius + negation canonicalization of DP coefficients eliminates trivial negation-map collisions that plagued earlier versions.

## Credits

- **CrackerJack** — Project lead, architecture, implementation
- **Aurelian** (Claude) — Co-developer, optimization, documentation
- **WhoCares** — Independent auditor, FIX-1 (negation filter)
- **Angel** — Independent auditor, FIX-2 (DP canonicalization)
- **Raziel** — Independent auditor

## License

MIT License. See [LICENSE](LICENSE) for details.
