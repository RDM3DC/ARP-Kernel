"""
ARP Interactive Viewer - Control panel with sliders for α, μ, dt, diffusion
Real-time parameter tuning to watch how ARP dynamics respond

Usage: python arp_viewer_interactive.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider

# Grid parameters
H, W = 256, 256

# Initial ARP parameters
params = {
    'alpha': 0.05,
    'mu': 0.01,
    'dt': 0.5,
    'diff': 0.1
}

# Initial fields
yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
I = np.exp(-((yy-80)**2+(xx-80)**2)/300.0) + \
    0.8*np.exp(-((yy-180)**2+(xx-180)**2)/500.0)
G = np.zeros_like(I)

def step(G, I, alpha, mu, dt, diff):
    """Single ARP update step"""
    lap = (
        np.roll(G,1,0) + np.roll(G,-1,0) +
        np.roll(G,1,1) + np.roll(G,-1,1) - 4*G
    )
    dG = alpha*np.abs(I) - mu*G + diff*lap
    G = np.maximum(G + dt*dG, 0.0)
    return G

# Setup figure with sliders
fig = plt.figure(figsize=(10, 9))
ax_main = plt.subplot2grid((6, 1), (0, 0), rowspan=5)
im = ax_main.imshow(G, cmap="inferno", vmin=0, vmax=1)
ax_main.set_title("ARP Conductance Field - Interactive Control", fontsize=14)
plt.colorbar(im, ax=ax_main, label="Conductance G")

text = ax_main.text(0.02, 0.98, '', transform=ax_main.transAxes,
                    color='white', fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

# Slider axes
ax_alpha = plt.axes([0.15, 0.12, 0.70, 0.02])
ax_mu    = plt.axes([0.15, 0.09, 0.70, 0.02])
ax_dt    = plt.axes([0.15, 0.06, 0.70, 0.02])
ax_diff  = plt.axes([0.15, 0.03, 0.70, 0.02])

# Create sliders
slider_alpha = Slider(ax_alpha, 'α (reinforce)', 0.0, 0.2, valinit=params['alpha'], valstep=0.005)
slider_mu    = Slider(ax_mu,    'μ (decay)',     0.0, 0.1, valinit=params['mu'],    valstep=0.005)
slider_dt    = Slider(ax_dt,    'Δt (step)',     0.1, 2.0, valinit=params['dt'],    valstep=0.1)
slider_diff  = Slider(ax_diff,  'diffusion',     0.0, 0.5, valinit=params['diff'],  valstep=0.01)

# Update parameter callbacks
def update_alpha(val):
    params['alpha'] = val

def update_mu(val):
    params['mu'] = val

def update_dt(val):
    params['dt'] = val

def update_diff(val):
    params['diff'] = val

slider_alpha.on_changed(update_alpha)
slider_mu.on_changed(update_mu)
slider_dt.on_changed(update_dt)
slider_diff.on_changed(update_diff)

frame_counter = [0]

def update(frame):
    global G
    frame_counter[0] += 1
    
    # Multiple updates per frame
    for _ in range(5):
        G = step(G, I, params['alpha'], params['mu'], params['dt'], params['diff'])
    
    im.set_array(G)
    
    # Update stats
    g_mean = G.mean()
    g_max = G.max()
    g_min = G.min()
    text.set_text(f"Frame: {frame_counter[0]}\n"
                  f"G_mean: {g_mean:.4f}\n"
                  f"G_max: {g_max:.4f}\n"
                  f"α={params['alpha']:.3f} μ={params['mu']:.3f}")
    
    # Auto-scale colorbar if max changes significantly
    current_vmax = im.get_clim()[1]
    if g_max > current_vmax * 1.2 or g_max < current_vmax * 0.5:
        im.set_clim(0, max(g_max * 1.1, 0.1))
    
    return [im, text]

ani = animation.FuncAnimation(fig, update, frames=400, interval=50, blit=True)
plt.show()
