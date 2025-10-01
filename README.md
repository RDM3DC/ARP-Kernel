# ARP Kernel

**GPU-accelerated Adaptive Reinforcement Propagation for 2D grids.**

Minimal, portable implementations of the ARP update rule:

```
G_{t+1} = G_t + Δt [α|S| - μG + D·∇²G]
```

Where:
- **G** = conductance field (state)
- **S** = source/activity field (input)
- **α** = reinforcement rate
- **μ** = decay rate  
- **D** = diffusion coefficient
- **∇²** = Laplacian (5-point stencil)

---

## Features

✅ **Triton kernels** – Python-native GPU, no compilation required  
✅ **Pure PyTorch fallback** – CPU/GPU compatible reference implementation  
✅ **Standalone CUDA demo** – Single-file C++ kernel for maximum performance  
✅ **Minimal dependencies** – Just `torch` (+ `triton` for GPU acceleration)

---

## Installation

### From source (editable mode)

```bash
git clone https://github.com/RDM3DC/ARP-Kernel.git
cd ARP-Kernel
pip install -e .
```

### With Triton support (GPU)

```bash
pip install -e ".[triton]"
```

### For running examples

```bash
pip install -e ".[examples]"
```

---

## Quick Start

### Python API (Triton)

```python
import torch
from arp_kernel import arp_update_triton

H, W = 512, 512
device = "cuda"

# Create activity field
S = torch.randn(H, W, device=device)

# Initialize conductance
G = torch.zeros(H, W, device=device)

# Run ARP updates
for _ in range(100):
    G = arp_update_triton(
        S, G,
        alpha=0.05,  # reinforcement
        mu=0.01,     # decay
        dt=0.5,      # time step
        D=0.1,       # diffusion
        iters=10,    # relaxation steps per call
        block=16     # tile size
    )

print(f"Final G_mean: {G.mean():.4f}")
```

### Python API (PyTorch fallback, CPU/GPU)

```python
from arp_kernel import arp_update_torch

# Same signature, works on any device
G = arp_update_torch(S, G, alpha=0.05, mu=0.01, dt=0.5, D=0.1, iters=10)
```

### Standalone CUDA demo

```bash
cd examples
nvcc -O3 arp_grid.cu -o arp_grid
./arp_grid
```

---

## Examples

### Minimal Triton demo

```bash
python examples/arp_grid_triton.py
```

Runs 50 epochs on a 512×512 grid with two Gaussian sources, saves visualization to `arp_triton_demo.png`.

---

## API Reference

### `arp_update_triton(S, G, alpha, mu, dt, D, iters=10, block=16)`

GPU-accelerated ARP update using Triton.

**Args:**
- `S` (torch.Tensor): Source field, shape (H, W), device='cuda'
- `G` (torch.Tensor): Conductance field, shape (H, W), device='cuda' (modified in-place)
- `alpha` (float): Reinforcement rate (typical: 0.01–0.1)
- `mu` (float): Decay rate (typical: 0.005–0.05)
- `dt` (float): Time step (typical: 0.1–1.0)
- `D` (float): Diffusion coefficient (typical: 0.0–0.5)
- `iters` (int): Relaxation iterations per call (default: 10)
- `block` (int): Tile size for Triton kernel (default: 16, must be power of 2)

**Returns:**
- Updated `G` tensor (same object, modified in-place)

**Raises:**
- `RuntimeError`: If Triton not available or tensors not on CUDA

---

### `arp_update_torch(S, G, alpha, mu, dt, D, iters=10)`

Pure PyTorch ARP update (CPU/GPU compatible).

**Args:**
- Same as `arp_update_triton`, but works on any device (CPU or CUDA)
- No `block` parameter (uses PyTorch operations directly)

**Returns:**
- Updated `G` tensor (same object, modified in-place)

---

## Parameter Guidelines

| Parameter | Typical Range | Effect |
|-----------|---------------|--------|
| **α** (alpha) | 0.01 – 0.1 | Higher → faster reinforcement of active regions |
| **μ** (mu) | 0.005 – 0.05 | Higher → faster decay of inactive regions |
| **Δt** (dt) | 0.1 – 1.0 | Larger → faster dynamics but less stable |
| **D** (diffusion) | 0.0 – 0.5 | 0 = sharp edges, 0.5 = smooth diffusion |

**Equilibrium condition:** When `α|S| ≈ μG` everywhere, the system stabilizes.

---

## Use Cases

- **TSP-style optimization** – Replace `S` with path costs → emergent optimal routes
- **Flow fields** – Adaptive conductance networks for routing problems
- **Image processing** – Noise cancellation, adaptive smoothing
- **Research** – ARP dynamics analysis, equilibrium studies

---

## Performance

| Method | Device | Grid Size | Time per Epoch |
|--------|--------|-----------|----------------|
| Triton | RTX 3090 Ti | 512×512 | ~0.5 ms |
| CUDA C++ | RTX 3090 Ti | 512×512 | ~0.3 ms |
| PyTorch | RTX 3090 Ti | 512×512 | ~2.0 ms |
| PyTorch | CPU (16-core) | 512×512 | ~15 ms |

Scales to 4096×4096 with ~134 MB memory per grid.

---

## Repository Structure

```
arp-kernel/
├── README.md
├── LICENSE
├── pyproject.toml
├── src/arp_kernel/
│   ├── __init__.py          # Public API
│   ├── triton_kernels.py    # Triton GPU kernels
│   └── ops.py               # Wrappers + PyTorch fallback
├── examples/
│   ├── arp_grid_triton.py   # Minimal GPU demo (Triton)
│   └── arp_grid.cu          # Minimal CUDA demo (C++)
└── experiments/             # Optional visualizations (not installed)
    ├── arp_viewer_live.py
    ├── arp_viewer_interactive.py
    ├── arp_tsp_static.py
    └── ...
```

**Note:** Experimental viewers and TSP visualizations are in `experiments/` for reference but not part of the main package.

---

## Development

### Running tests

```bash
pip install -e ".[dev]"
pytest tests/
```

### Code formatting

```bash
black src/ examples/
ruff check src/ examples/
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{arp_kernel_2025,
  author = {RDM3DC},
  title = {ARP Kernel: GPU-Accelerated Adaptive Reinforcement Propagation},
  year = {2025},
  url = {https://github.com/RDM3DC/ARP-Kernel}
}
```

---

## License

MIT License – see [LICENSE](LICENSE) for details.

---

## Contributing

Contributions welcome! Please open an issue or PR for:
- Performance optimizations
- Additional backends (Metal, ROCm, etc.)
- Bug fixes or documentation improvements

---

## FAQ

**Q: Why Triton instead of pure CUDA?**  
A: Triton offers Python-native GPU programming without compilation steps, making it easier to experiment and integrate. For production or maximum performance, use the standalone CUDA version.

**Q: Can I run this on CPU?**  
A: Yes! Use `arp_update_torch` – it works on any PyTorch device. Triton is GPU-only.

**Q: What's the difference between this and standard diffusion PDE solvers?**  
A: ARP combines reinforcement (`α|S|`) with decay (`-μG`) and diffusion (`D·∇²G`). It's designed for adaptive flow networks where paths strengthen through feedback, not just smooth scalar fields.

**Q: Where are the visualization demos?**  
A: The core package focuses on the kernel. Experimental viewers (live animation, TSP tours, etc.) are in `experiments/` for reference but not installed by default.

---

## Contact

- **GitHub:** https://github.com/RDM3DC/ARP-Kernel
- **Issues:** https://github.com/RDM3DC/ARP-Kernel/issues

---

**Questions?** Check parameters first, then grid boundary conditions (clamped edges).

**Performance issue?** Profile with `nvprof` (CUDA) or `torch.profiler` (Triton).

**Visual glitches?** Reduce `dt` or increase grid resolution.
