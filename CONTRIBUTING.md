# Contributing to Bolero

Thank you for your interest in contributing to the Bolero ECDLP Solver!

## Getting Started

### Prerequisites

- **CUDA Toolkit** 12.0+ (13.2 recommended)
- **MSVC** (Visual Studio 2022 Build Tools)
- **Python** 3.10+
- **NVIDIA GPU** with Compute Capability 8.6+ (RTX 30xx/40xx/50xx)

### Building

```bat
cd build
build_cuda.bat
```

### Running Tests

```bat
cd tests
build_tests.bat
```

All 99 tests must pass before submitting changes.

## How to Contribute

### Reporting Issues

- Use GitHub Issues for bug reports and feature requests
- Include your GPU model, CUDA version, and OS
- For solver issues, include the kernel register count and spill count from build output

### Code Contributions

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Make your changes
4. Run the full test suite (99/99 must pass)
5. Submit a Pull Request

### Areas Where Help Is Welcome

- **Performance optimization**: Reducing register count, improving occupancy
- **New GPU architectures**: Testing on AMD (HIP), Intel (SYCL/oneAPI)
- **Curve support**: Extending to other binary Koblitz curves (GF(2^131), GF(2^163))
- **Server improvements**: Dashboard enhancements, monitoring, alerting
- **Documentation**: Mathematical explanations, tutorials, examples
- **Testing**: Additional test vectors, edge cases, fuzzing

## Code Style

- **CUDA/C**: K&R braces, 4-space indent, `snake_case` for functions and variables
- **Python**: PEP 8, type hints encouraged
- **Comments**: Explain *why*, not *what*. Mathematical references welcome.

## Architecture Guidelines

- **Zero register spills**: Any kernel change must maintain 0 spill stores/loads
- **No dynamic memory**: The CUDA kernel must not use malloc/new
- **Walk table in __constant__**: Do not move the walk table to shared or global memory
- **Backward compatibility**: Server API changes must not break existing agents

## Security

- Never commit credentials, API keys, or private keys
- Use `--cert-file` for curve parameters, never hardcode them
- Walk tables must be SHA256-bound to the project

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
