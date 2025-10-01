# ARP Kernel Demo - GPU Adaptive Conductance

Minimal GPU implementations of **ARP-style adaptive conductance** on 2D grids.

## Core Equation

$$G_{t+1} = G_t + \Delta t \left[ \alpha |I| - \mu G_t \right] + \text{diffusion}$$

Where:
- $G$ = conductance field (what we're solving for)
- $I$ = activity/input field (drives reinforcement)
- $\alpha$ = reinforcement rate (strengthen active regions)
- $\mu$ = decay rate (weaken unused regions)
- $\Delta t$ = time step
- diffusion = optional Laplacian smoothing

## Files

### 1. `arp_grid.cu` - CUDA C++ Kernel
High-performance GPU implementation with shared memory tiling.

**Compile & Run:**
```bash
nvcc -O3 arp_grid.cu -o arp_grid
./arp_grid
```

**Features:**
- Shared memory optimization with halo cells
- 512×512 grid @ 1000 iterations in milliseconds
- Scales perfectly on dual 3090 Ti

---

### 2. `arp_grid_triton.py` - Triton (Python) Kernel
Python-first GPU kernel using OpenAI Triton.

**Install:**
```bash
pip install triton==2.1 torch --extra-index-url https://download.pytorch.org/whl/cu121
```

**Run:**
```bash
python arp_grid_triton.py
```

**Features:**
- Python-native GPU programming
- Easy to modify and experiment
- Auto-tunes block sizes

---

### 3. `arp_viewer_live.py` - Live Animation Viewer
Watch the conductance field evolve in real-time.

**Run:**
```bash
python arp_viewer_live.py
```

**What you'll see:**
- 🔥 **Bright zones**: reinforced by high activity (α|I|)
- 🌑 **Dark zones**: decayed unused regions (−μG)
- 🌊 **Diffusion glow**: spreading ER-fluid effect

Frame-by-frame visualization of self-organizing "veins" forming and stabilizing.

---

### 4. `arp_viewer_interactive.py` - Interactive Control Panel
Real-time parameter tuning with sliders.

**Run:**
```bash
python arp_viewer_interactive.py
```

**Controls:**
- **α slider**: reinforcement strength (0.0 - 0.2)
- **μ slider**: decay rate (0.0 - 0.1)
- **Δt slider**: time step size (0.1 - 2.0)
- **diffusion slider**: smoothing strength (0.0 - 0.5)

Watch how the system responds instantly to parameter changes.

---

### 5. `arp_tsp_static.py` - Scenario-Based TSP Analogy
Static-city experiments that contrast ARP flow dynamics with a reference TSP tour.

**Run (soft inner hub that fades away):**
```bash
python arp_tsp_static.py
```

**Other layouts:**
```bash
# Outer ring only
python arp_tsp_static.py --scenario ring

# Force the inner hub to stay reinforced (compare to default)
python arp_tsp_static.py --scenario ring-core --inner-weight-start 1.0 --inner-weight-final 1.0
```

**Highlights:**
- Multi-phase α/μ/diff schedule shows flood ➜ prune ➜ converge behavior.
- Group-weight controls demonstrate why ARP prefers loops over hub-and-spoke meshes.
- Cyan overlay tracks the strongest conductance paths against a nearest-neighbor baseline.

---

## Quick Start

```bash
# Python viewers (easiest to start)
python arp_viewer_live.py

# Triton GPU (requires CUDA)
python arp_grid_triton.py

# CUDA C++ (best performance)
nvcc -O3 arp_grid.cu -o arp_grid && ./arp_grid
```

---

## Use Cases

### 🧭 TSP-style Optimization
Replace `I` with path costs → watch optimal routes emerge

### 🌊 Flow Fields & Diffusion
Use for noise cancellation, image processing, adaptive geometry

### 🔬 ARP Research
- Log `G_mean` over time to track equilibrium (slope → 1.9184)
- Measure entropy: `H = -Σ G log G`
- Compare α/μ schedules

### 🎬 Kickstarter Visuals
Render isosurfaces/contours showing "winning paths" consolidating

---

## Parameters Guide

| Parameter | Typical Range | Effect |
|-----------|---------------|--------|
| **α** (alpha) | 0.01 - 0.1 | Reinforcement speed. Higher → faster growth |
| **μ** (mu) | 0.005 - 0.05 | Decay rate. Higher → faster pruning |
| **Δt** (dt) | 0.1 - 1.0 | Time step. Larger → faster but less stable |
| **diff** | 0.0 - 0.5 | Diffusion. 0=sharp edges, 0.5=smooth clouds |

**Equilibrium condition:** When `α|I| ≈ μG` everywhere, the system stabilizes.

---

## Scaling to Large Grids

The kernels scale trivially. To run 4K×4K:

**CUDA:**
```cpp
const int H=4096, W=4096;  // Just change these lines
```

**Triton:**
```python
H, W = 4096, 4096  # That's it
```

Memory usage: 4096² × 4 bytes × 2 (I + G) = ~134 MB per grid.

---

## Next Steps

1. **Replace synthetic Gaussians** with real data:
   - Gradient magnitudes from images
   - Current flows from circuit solver
   - Residuals from optimization
   - Error maps from neural nets

2. **Log dynamics:**
   ```python
   stats = []
   for t in range(iterations):
       stats.append({'t': t, 'G_mean': G.mean(), 'G_max': G.max()})
   ```

3. **Export visualization:**
   ```python
   plt.imsave('arp_frame.png', G, cmap='inferno')
   ```

4. **Multi-scale:** Run small grid for exploration, large grid for publication

---

## Why This Matters

This is the **core ARP loop** distilled to ~50 lines of GPU code:

- Same math as your RealignR slope analysis
- Same principle as TSP path reinforcement
- Same dynamics as quantum collapse steering
- Same mechanism as adaptive geometry flows

**One kernel, ten experiments.** Just swap what `I` means.

---

## Hardware Notes

- **Tested on:** Dual RTX 3090 Ti
- **Min requirements:** Any CUDA-capable GPU (GTX 1060+)
- **CPU fallback:** The Python viewers work on CPU (slower but fine for demos)

---

## License

Public domain / MIT / your choice. This is research code—use it however helps your work.

---

**Questions?** Check parameters first, then grid boundary conditions (clamped edges).

**Performance issue?** Profile with `nvprof` (CUDA) or `torch.profiler` (Triton).

**Visual glitches?** Reduce `dt` or increase grid resolution.
