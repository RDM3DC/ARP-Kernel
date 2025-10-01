"""
ARP Moving Sources Viewer - CPU version without Triton
Watch conductance field chase a moving source in real-time

Usage: python arp_viewer_moving.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Grid parameters
H, W = 512, 512

# ARP parameters - tuned for visible dynamics
alpha, mu, dt, diff = 0.08, 0.015, 0.5, 0.15

# Initial fields
yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
G = np.zeros((H, W), dtype=np.float32)

def step(G, I, alpha, mu, dt, diff):
    """Single ARP update step with diffusion"""
    lap = (
        np.roll(G, 1, axis=0) + np.roll(G, -1, axis=0) +
        np.roll(G, 1, axis=1) + np.roll(G, -1, axis=1) - 4*G
    )
    dG = alpha*np.abs(I) - mu*G + diff*lap
    G = np.maximum(G + dt*dG, 0.0)
    return G

# Setup figure
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(G, cmap="inferno", vmin=0, vmax=1)
ax.set_title("ARP Conductance Field - Moving Source", fontsize=14)
plt.colorbar(im, ax=ax, label="Conductance G")

text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
               color='white', fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

frame_counter = [0]

def update(frame):
    global G
    frame_counter[0] += 1
    
    # Moving source: orbits in a circle
    t = frame * 0.1
    center_y = 128 + 30 * np.sin(t)
    center_x = 160 + 30 * np.cos(t)
    
    # Create activity field I with moving + stationary sources
    I = np.exp(-((yy - center_y)**2 + (xx - center_x)**2) / 400.0) \
      + 0.8 * np.exp(-((yy - 380)**2 + (xx - 360)**2) / 900.0)
    
    # Multiple updates per frame for smoother dynamics
    for _ in range(10):
        G = step(G, I, alpha, mu, dt, diff)
    
    im.set_array(G)
    
    # Update stats
    g_mean = G.mean()
    g_max = G.max()
    text.set_text(f"Frame: {frame_counter[0]}\n"
                  f"G_mean: {g_mean:.4f}\n"
                  f"G_max: {g_max:.4f}\n"
                  f"α={alpha:.3f} μ={mu:.3f}")
    
    return [im, text]

print("Starting animation with moving sources...")
print("Close the window to stop.")
print(f"Parameters: α={alpha}, μ={mu}, Δt={dt}, diffusion={diff}")

ani = animation.FuncAnimation(fig, update, frames=500, interval=50, blit=True, repeat=True)
plt.tight_layout()
plt.show()
