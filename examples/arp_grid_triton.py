"""Minimal ARP Triton demo - watch conductance evolve.

Install: pip install torch triton matplotlib
Run:     python examples/arp_grid_triton.py
"""

import torch
import matplotlib.pyplot as plt
from arp_kernel import arp_update_triton


def main():
    # Grid setup
    H = W = 512
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("⚠️  No CUDA detected. Triton requires GPU. Use arp_update_torch for CPU.")
        return
    
    # ARP parameters
    alpha = 0.05   # reinforcement
    mu = 0.01      # decay
    dt = 0.5       # time step
    D = 0.1        # diffusion
    
    # Create activity field: two Gaussians
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    
    S = torch.exp(-((yy - 128) ** 2 + (xx - 160) ** 2) / 400.0) + \
        0.8 * torch.exp(-((yy - 380) ** 2 + (xx - 360) ** 2) / 900.0)
    
    # Initialize conductance
    G = torch.zeros_like(S)
    
    print("=" * 60)
    print("ARP Triton Kernel Demo")
    print("=" * 60)
    print(f"Grid: {H}×{W} on {device}")
    print(f"Parameters: α={alpha}, μ={mu}, Δt={dt}, D={D}")
    print("Running 50 epochs (10 iterations each)...")
    print()
    
    # Evolve
    for epoch in range(50):
        G = arp_update_triton(S, G, alpha, mu, dt, D, iters=10, block=16)
        
        if epoch % 10 == 0:
            g_mean = G.mean().item()
            g_max = G.max().item()
            print(f"Epoch {epoch:3d}: G_mean={g_mean:.4f}, G_max={g_max:.4f}")
    
    print()
    print("Final conductance field:")
    print(f"  Mean: {G.mean().item():.4f}")
    print(f"  Max:  {G.max().item():.4f}")
    print(f"  Std:  {G.std().item():.4f}")
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.imshow(S.cpu().numpy(), cmap="viridis", origin="upper")
    ax1.set_title("Activity Field S")
    ax1.axis("off")
    
    im = ax2.imshow(G.cpu().numpy(), cmap="inferno", origin="upper")
    ax2.set_title("Conductance Field G (after 50 epochs)")
    ax2.axis("off")
    plt.colorbar(im, ax=ax2, label="Conductance")
    
    plt.tight_layout()
    plt.savefig("arp_triton_demo.png", dpi=150, bbox_inches="tight")
    print()
    print("Saved visualization to: arp_triton_demo.png")
    plt.show()


if __name__ == "__main__":
    main()
