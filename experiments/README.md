# ARP Kernel - Experiments

This directory contains experimental visualization demos and TSP analogies.

These scripts are **not part of the main `arp-kernel` package** but are provided for reference and experimentation.

## Viewers

### `arp_viewer_live.py`
Real-time animation of ARP conductance evolution.

```bash
python experiments/arp_viewer_live.py
```

Watch the field evolve with default parameters.

---

### `arp_viewer_interactive.py`
Interactive parameter tuning with sliders (α, μ, Δt, diffusion).

```bash
python experiments/arp_viewer_interactive.py
```

Adjust parameters in real-time and see immediate effects.

---

### `arp_viewer_moving.py`
Moving Gaussian sources with dynamic conductance fields.

```bash
python experiments/arp_viewer_moving.py
```

Demonstrates how ARP responds to non-stationary inputs.

---

## TSP Analogies

### `arp_tsp_static.py`
Static-city TSP experiments with configurable scenarios.

```bash
# Default: outer ring + soft inner nodes
python experiments/arp_tsp_static.py

# Outer ring only
python experiments/arp_tsp_static.py --scenario ring

# Force inner hub (persistent spoke mesh)
python experiments/arp_tsp_static.py --scenario ring-core --inner-weight-start 1.0 --inner-weight-final 1.0
```

Shows multi-phase α/μ/diff schedule and path emergence vs. reference TSP tour.

---

### `arp_tsp_demo.py`
Moving cities with obstacles and dynamic pathfinding.

```bash
python experiments/arp_tsp_demo.py
```

---

## Dependencies

These scripts require additional packages beyond the core `arp-kernel`:

```bash
pip install matplotlib numpy
```

---

## Note

These are research/exploration tools, not production code. They demonstrate ARP behavior in various scenarios but are not optimized or tested for reliability.

For the core kernel API, see the main `README.md` and `src/arp_kernel/`.
