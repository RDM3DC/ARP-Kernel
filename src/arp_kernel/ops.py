"""High-level ARP operations with Triton and PyTorch fallback."""

from __future__ import annotations

import torch

try:
    import triton
    from .triton_kernels import arp_step_kernel
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def arp_update_triton(
    S: torch.Tensor,
    G: torch.Tensor,
    alpha: float,
    mu: float,
    dt: float,
    D: float,
    iters: int = 10,
    block: int = 16,
) -> torch.Tensor:
    """Update conductance field G using Triton-accelerated ARP kernel.
    
    Performs in-place updates: G += dt * (alpha*|S| - mu*G + D*laplacian(G))
    
    Args:
        S: Source/activity field (H×W tensor on CUDA)
        G: Conductance field (H×W tensor on CUDA, modified in-place)
        alpha: Reinforcement rate (typical: 0.01–0.1)
        mu: Decay rate (typical: 0.005–0.05)
        dt: Time step (typical: 0.1–1.0)
        D: Diffusion coefficient (typical: 0.0–0.5)
        iters: Number of relaxation iterations per call
        block: Tile size for Triton kernel (power of 2, typically 16 or 32)
    
    Returns:
        Updated G tensor (same object, modified in-place)
    
    Raises:
        RuntimeError: If Triton is not available or tensors are not on CUDA
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton not available. Install with: pip install triton torch"
        )
    
    if not S.is_cuda or not G.is_cuda:
        raise RuntimeError("arp_update_triton requires CUDA tensors")
    
    H, W = S.shape
    grid = ((H + block - 1) // block, (W + block - 1) // block)
    
    arp_step_kernel[grid](
        S,
        G,
        H,
        W,
        float(alpha),
        float(mu),
        float(dt),
        float(D),
        int(iters),
        BLOCK_H=block,
        BLOCK_W=block,
    )
    
    return G


def arp_update_torch(
    S: torch.Tensor,
    G: torch.Tensor,
    alpha: float,
    mu: float,
    dt: float,
    D: float,
    iters: int = 10,
) -> torch.Tensor:
    """Update conductance field G using pure PyTorch (CPU/GPU fallback).
    
    Slower than Triton but works on any device. Uses torch.nn.functional.pad
    for boundary handling (Neumann conditions via replication).
    
    Args:
        S: Source/activity field (H×W tensor)
        G: Conductance field (H×W tensor, modified in-place)
        alpha: Reinforcement rate
        mu: Decay rate
        dt: Time step
        D: Diffusion coefficient
        iters: Number of relaxation iterations
    
    Returns:
        Updated G tensor (same object, modified in-place)
    """
    for _ in range(iters):
        # 5-point stencil via padding (Neumann BCs)
        gU = torch.nn.functional.pad(G, (0, 0, 1, 0), mode="replicate")[:-1, :]
        gD = torch.nn.functional.pad(G, (0, 0, 0, 1), mode="replicate")[1:, :]
        gL = torch.nn.functional.pad(G, (1, 0, 0, 0), mode="replicate")[:, :-1]
        gR = torch.nn.functional.pad(G, (0, 1, 0, 0), mode="replicate")[:, 1:]
        
        lap = gL + gR + gU + gD - 4.0 * G
        
        # ARP update
        G.add_(dt * (alpha * S.abs() - mu * G + D * lap))
        G.clamp_min_(0.0)
    
    return G
