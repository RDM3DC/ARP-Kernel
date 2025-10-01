"""
ARP TSP Demo - Traveling Salesman Path Emergence
Multiple moving "cities" with adaptive conductance finding optimal routes
Obstacles block diffusion to create interesting path constraints

Usage: python arp_tsp_demo.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle

# Grid parameters
H, W = 512, 512

# ARP parameters - tuned for path emergence
alpha = 0.12      # Higher reinforcement for strong paths
mu = 0.03         # Higher decay to prune weak paths
dt = 0.4
diff = 0.25       # More diffusion for path exploration

# TSP cities setup
num_cities = 6
cities = []
city_velocities = []

# Initialize cities with random positions and velocities
np.random.seed(42)
for i in range(num_cities):
    angle = (2 * np.pi * i) / num_cities
    radius = 150
    x = W//2 + radius * np.cos(angle)
    y = H//2 + radius * np.sin(angle)
    cities.append([y, x])
    
    # Small random velocities for movement
    vx = np.random.uniform(-0.5, 0.5)
    vy = np.random.uniform(-0.5, 0.5)
    city_velocities.append([vy, vx])

cities = np.array(cities, dtype=np.float32)
city_velocities = np.array(city_velocities, dtype=np.float32)

# Obstacles (barriers that block conductance)
obstacles = [
    # (y, x, height, width) - rectangular barriers
    (200, 150, 60, 15),
    (250, 350, 80, 15),
    (150, 300, 15, 70),
    (350, 180, 15, 80),
]

# Create obstacle mask
obstacle_mask = np.ones((H, W), dtype=np.float32)
for (oy, ox, oh, ow) in obstacles:
    y_start = max(0, int(oy))
    y_end = min(H, int(oy + oh))
    x_start = max(0, int(ox))
    x_end = min(W, int(ox + ow))
    obstacle_mask[y_start:y_end, x_start:x_end] = 0.0

# Initial fields
yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
G = np.zeros((H, W), dtype=np.float32)

def create_activity_field(cities, city_radius=25):
    """Create activity field I from city positions"""
    I = np.zeros((H, W), dtype=np.float32)
    for cy, cx in cities:
        dist_sq = (yy - cy)**2 + (xx - cx)**2
        I += np.exp(-dist_sq / (2 * city_radius**2))
    return I

def step(G, I, alpha, mu, dt, diff, obstacle_mask):
    """Single ARP update step with diffusion and obstacle blocking"""
    # Laplacian for diffusion
    lap = (
        np.roll(G, 1, axis=0) + np.roll(G, -1, axis=0) +
        np.roll(G, 1, axis=1) + np.roll(G, -1, axis=1) - 4*G
    )
    
    # ARP dynamics: reinforce where active, decay elsewhere, diffuse
    dG = alpha * np.abs(I) - mu * G + diff * lap
    G = np.maximum(G + dt * dG, 0.0)
    
    # Apply obstacle mask (zero conductance at obstacles)
    G = G * obstacle_mask
    
    return G

def update_cities(cities, city_velocities, bounds_margin=40):
    """Update city positions and bounce off walls"""
    cities += city_velocities
    
    # Bounce off boundaries
    for i in range(len(cities)):
        if cities[i, 0] < bounds_margin or cities[i, 0] > H - bounds_margin:
            city_velocities[i, 0] *= -1
            cities[i, 0] = np.clip(cities[i, 0], bounds_margin, H - bounds_margin)
        if cities[i, 1] < bounds_margin or cities[i, 1] > W - bounds_margin:
            city_velocities[i, 1] *= -1
            cities[i, 1] = np.clip(cities[i, 1], bounds_margin, W - bounds_margin)
    
    return cities, city_velocities

# Setup figure with dual view
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Left: Conductance field
im1 = ax1.imshow(G, cmap="inferno", vmin=0, vmax=1.5)
ax1.set_title("Conductance Field G (Paths Emerge)", fontsize=14)
plt.colorbar(im1, ax=ax1, label="Conductance G")

# Draw obstacles
for (oy, ox, oh, ow) in obstacles:
    rect = Rectangle((ox, oy), ow, oh, linewidth=2, 
                     edgecolor='cyan', facecolor='none', linestyle='--')
    ax1.add_patch(rect)

# City markers - initialize with actual positions
city_circles_ax1 = []
city_labels_ax1 = []
for i, (cy, cx) in enumerate(cities):
    line, = ax1.plot([cx], [cy], 'o', color='lime', markersize=12, 
                     markeredgecolor='white', markeredgewidth=2)
    city_circles_ax1.append(line)
    label = ax1.text(cx, cy, f'{i+1}', color='white', fontsize=10, 
                     ha='center', va='center', weight='bold')
    city_labels_ax1.append(label)

# Right: Activity field I
I = create_activity_field(cities)
im2 = ax2.imshow(I, cmap="viridis", vmin=0, vmax=1)
ax2.set_title("Activity Field I (City Positions)", fontsize=14)
plt.colorbar(im2, ax=ax2, label="Activity I")

# Draw obstacles on right panel too
for (oy, ox, oh, ow) in obstacles:
    rect = Rectangle((ox, oy), ow, oh, linewidth=2, 
                     edgecolor='red', facecolor='none', linestyle='--')
    ax2.add_patch(rect)

city_circles_ax2 = []
city_labels_ax2 = []
for i, (cy, cx) in enumerate(cities):
    line, = ax2.plot([cx], [cy], 'o', color='yellow', markersize=12, 
                     markeredgecolor='black', markeredgewidth=2)
    city_circles_ax2.append(line)
    label = ax2.text(cx, cy, f'{i+1}', color='black', fontsize=10, 
                     ha='center', va='center', weight='bold')
    city_labels_ax2.append(label)

# Stats text
text = fig.text(0.5, 0.95, '', ha='center', fontsize=12, weight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

frame_counter = [0]

def update(frame):
    global G, cities, city_velocities
    frame_counter[0] += 1
    
    # Update city positions
    cities, city_velocities = update_cities(cities, city_velocities)
    
    # Create activity field from current city positions
    I = create_activity_field(cities, city_radius=30)
    
    # Multiple ARP updates per frame
    for _ in range(5):
        G = step(G, I, alpha, mu, dt, diff, obstacle_mask)
    
    # Update conductance field
    im1.set_array(G)
    
    # Update activity field
    im2.set_array(I)
    
    # Update city markers on both panels
    for i, (cy, cx) in enumerate(cities):
        city_circles_ax1[i].set_data([cx], [cy])
        city_labels_ax1[i].set_position((cx, cy))
        city_circles_ax2[i].set_data([cx], [cy])
        city_labels_ax2[i].set_position((cx, cy))
    
    # Update stats
    g_mean = G.mean()
    g_max = G.max()
    path_strength = G.sum()
    
    text.set_text(f"Frame: {frame_counter[0]} | G_mean: {g_mean:.4f} | "
                  f"G_max: {g_max:.4f} | Path Strength: {path_strength:.1f} | "
                  f"Cities: {num_cities}")
    
    # Auto-scale conductance colorbar
    if g_max > im1.get_clim()[1] * 0.8:
        im1.set_clim(0, g_max * 1.2)

print("=" * 70)
print("ARP TSP PATH-FINDING DEMO")
print("=" * 70)
print(f"Cities: {num_cities} (moving randomly)")
print(f"Obstacles: {len(obstacles)} barriers blocking diffusion")
print(f"Parameters: α={alpha}, μ={mu}, Δt={dt}, diffusion={diff}")
print()
print("WATCH FOR:")
print("  • Conductance paths forming between cities (left panel)")
print("  • Paths avoiding obstacles")
print("  • Weak paths decaying, strong paths reinforcing")
print("  • As cities move, paths adapt and reroute")
print()
print("Close window to stop.")
print("=" * 70)

ani = animation.FuncAnimation(fig, update, frames=1000, interval=50, blit=False, repeat=True)
plt.tight_layout()
plt.show()
