"""ARP Kernel - Adaptive Reinforcement Propagation on 2D grids.

Provides GPU-accelerated (Triton) and CPU fallback implementations of the ARP update:
    G_{t+1} = G_t + Δt [α|S| - μG_t + D·∇²G]

Where:
    G = conductance field (state)
    S = source/activity field (input)
    α = reinforcement rate
    μ = decay rate
    D = diffusion coefficient
"""

__version__ = "0.1.0"

from .ops import arp_update_triton, arp_update_torch

__all__ = ["arp_update_triton", "arp_update_torch"]
