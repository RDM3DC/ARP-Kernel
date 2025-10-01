"""Triton kernels for ARP updates."""

import triton
import triton.language as tl


@triton.jit
def arp_step_kernel(
    S_ptr,
    G_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    alpha,
    mu,
    dt,
    D,
    iters: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """ARP kernel: G += dt * (alpha*|S| - mu*G + D*laplacian(G))
    
    Performs `iters` in-place updates with 5-point stencil diffusion.
    Uses Triton block-level parallelism for efficient GPU execution.
    
    Args:
        S_ptr: Source/activity field (H×W)
        G_ptr: Conductance field (H×W, updated in-place)
        H, W: Grid dimensions
        alpha: Reinforcement rate
        mu: Decay rate
        dt: Time step
        D: Diffusion coefficient
        iters: Number of relaxation steps per kernel invocation
        BLOCK_H, BLOCK_W: Tile dimensions
    """
    # Compute block position
    r0 = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    c0 = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    
    R = r0[:, None]
    C = c0[None, :]
    
    # Clamp to grid bounds
    r = tl.minimum(tl.maximum(R, 0), H - 1)
    c = tl.minimum(tl.maximum(C, 0), W - 1)
    idx = r * W + c
    
    mask = (R < H) & (C < W)
    
    # Load initial conductance
    g = tl.load(G_ptr + idx, mask=mask, other=0.0)
    
    # Relaxation loop
    for _ in range(iters):
        # Neighbor indices (clamped)
        rU = tl.maximum(r - 1, 0)
        rD = tl.minimum(r + 1, H - 1)
        cL = tl.maximum(c - 1, 0)
        cR = tl.minimum(c + 1, W - 1)
        
        # Load neighbors
        gL = tl.load(G_ptr + (r * W + cL), mask=mask, other=0.0)
        gR = tl.load(G_ptr + (r * W + cR), mask=mask, other=0.0)
        gU = tl.load(G_ptr + (rU * W + c), mask=mask, other=0.0)
        gD = tl.load(G_ptr + (rD * W + c), mask=mask, other=0.0)
        
        # 5-point Laplacian
        lap = gL + gR + gU + gD - 4.0 * g
        
        # Load source
        s = tl.load(S_ptr + idx, mask=mask, other=0.0)
        
        # ARP update: dG/dt = alpha*|S| - mu*G + D*laplacian(G)
        g = tl.maximum(g + dt * (alpha * tl.abs(s) - mu * g + D * lap), 0.0)
        
        # Store back
        tl.store(G_ptr + idx, g, mask=mask)
