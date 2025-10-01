"""
ARP Live Viewer - Watch conductance fields evolve in real-time
Shows "ER-fluid fog" forming and decaying frame by frame

Usage: python arp_viewer_live.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Parameters
H, W = 256, 256
alpha, mu, dt, diff = 0.05, 0.01, 0.5, 0.1

# Initial fields
yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
I = np.exp(-((yy-80)**2+(xx-80)**2)/300.0) + \
    0.8*np.exp(-((yy-180)**2+(xx-180)**2)/500.0)
G = np.zeros_like(I)

def step(G, I):
    """Single ARP update step with diffusion"""
    # Laplacian for diffusion
    lap = (
        np.roll(G,1,0) + np.roll(G,-1,0) +
        np.roll(G,1,1) + np.roll(G,-1,1) - 4*G
    )
    dG = alpha*np.abs(I) - mu*G + diff*lap
    G = np.maximum(G + dt*dG, 0.0)
    return G

# Matplotlib animation
fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(G, cmap="inferno", animated=True, vmin=0, vmax=1)
ax.set_title("ARP Conductance Field - Live Evolution", fontsize=14)
ax.set_xlabel("X")
ax.set_ylabel("Y")
plt.colorbar(im, ax=ax, label="Conductance G")

frame_counter = [0]
text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
               color='white', fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

def update(frame):
    global G
    frame_counter[0] += 1
    
    # Multiple updates per frame for speed
    for _ in range(5):
        G = step(G, I)
    
    im.set_array(G)
    
    # Update stats
    g_mean = G.mean()
    g_max = G.max()
    text.set_text(f'Frame: {frame_counter[0]}\nG_mean: {g_mean:.4f}\nG_max: {g_max:.4f}')
    
    return [im, text]

ani = animation.FuncAnimation(fig, update, frames=200, interval=50, blit=True)
plt.tight_layout()
plt.show()
