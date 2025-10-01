# pip install triton==2.1 torch --extra-index-url https://download.pytorch.org/whl/cu121
import torch
import triton
import triton.language as tl

@triton.jit
def arp_step_kernel(I, G, H, W, alpha, mu, dt, diff, iters,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    c0 = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    R = r0[:, None]; C = c0[None, :]

    r = tl.max(tl.minimum(R, H-1), 0)
    c = tl.max(tl.minimum(C, W-1), 0)
    idx = r * W + c
    mask = (R < H) & (C < W)

    g = tl.load(G + idx, mask=mask, other=0.0)
    Iabs = tl.abs(tl.load(I + idx, mask=mask, other=0.0))

    for _ in range(iters):
        lap = 0.0
        if diff != 0.0:
            rU = tl.max(r-1, 0); rD = tl.minimum(r+1, H-1)
            cL = tl.max(c-1, 0); cR = tl.minimum(c+1, W-1)
            gL = tl.load(G + (r * W + cL), mask=mask, other=0.0)
            gR = tl.load(G + (r * W + cR), mask=mask, other=0.0)
            gU = tl.load(G + (rU * W + c), mask=mask, other=0.0)
            gD = tl.load(G + (rD * W + c), mask=mask, other=0.0)
            lap = gL + gR + gU + gD - 4.0 * g

        dG = alpha * Iabs - mu * g + diff * lap
        g = tl.maximum(g + dt * dG, 0.0)

        tl.store(G + idx, g, mask=mask)  # in-place (Gauss–Seidel-like)

# ---- driver with moving sources
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import numpy as np
    
    H, W = 512, 512
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing='ij')
    
    G = torch.zeros((H,W), device=device, dtype=torch.float32)
    alpha, mu, dt, diff = 0.08, 0.015, 0.5, 0.15
    
    if device == 'cuda':
        grid = (triton.cdiv(H, 16), triton.cdiv(W, 16))
    
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(G.cpu().numpy(), cmap="inferno", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Conductance G")
    title = ax.set_title(f"Frame 0 | G_mean=0.0000")
    
    def update(frame):
        # Moving sources for continuous dynamics
        t = frame * 0.1
        I = torch.exp(-((yy-128-30*torch.sin(torch.tensor(t)))**2+(xx-160-30*torch.cos(torch.tensor(t)))**2)/400.0) \
          + 0.8*torch.exp(-((yy-380)**2+(xx-360)**2)/900.0)
        
        if device == 'cuda':
            for _ in range(10):
                arp_step_kernel[grid](I, G, H, W, alpha, mu, dt, diff, 1,
                                      BLOCK_H=16, BLOCK_W=16)
        else:
            # CPU fallback
            for _ in range(10):
                I_np = I.cpu().numpy()
                G_np = G.cpu().numpy()
                lap = (
                    np.roll(G_np,1,axis=0) + np.roll(G_np,-1,axis=0) +
                    np.roll(G_np,1,axis=1) + np.roll(G_np,-1,axis=1) - 4*G_np
                )
                dG = alpha*np.abs(I_np) - mu*G_np + diff*lap
                G_np = np.maximum(G_np + dt*dG, 0.0)
                G.copy_(torch.from_numpy(G_np))
        
        im.set_array(G.cpu().numpy())
        title.set_text(f"Frame {frame} | G_mean={G.mean().item():.4f} | G_max={G.max().item():.4f}")
        return [im, title]
    
    print("Starting animation with moving sources...")
    print("Close the window to stop.")
    ani = animation.FuncAnimation(fig, update, frames=500, interval=50, blit=True, repeat=True)
    plt.tight_layout()
    plt.show()
