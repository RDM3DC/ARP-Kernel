"""ARP TSP Visualizer
--------------------

Demonstrates Adaptive Reinforcement Propagation (ARP) on a 2D grid and
compares the emergent conductance network to classical TSP tours.

Usage examples:
    python arp_tsp_static.py                    # default ring + soft inner nodes
    python arp_tsp_static.py --scenario ring    # no inner cities
    python arp_tsp_static.py --scenario ring-core --inner-weight-start 1.0
                                                     --inner-weight-final 1.0              # force hub
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

# Grid parameters
H, W = 600, 600

# Initial conductance baseline (ensures whole field starts bright)
G_INIT_VALUE = 12.0

# Global ARP schedule (phases shared across scenarios)
FILL_FRAMES = 80        # pure fill for first 80 frames
RAMP_FRAMES = 80        # blend fill ➜ prune over next 80 frames
FINAL_RAMP_FRAMES = 60  # blend prune ➜ final over next 60 frames

FILL_PARAMS = {
    "alpha": 0.30,
    "mu": 0.005,
    "dt": 0.5,
    "diff": 0.50,
}

PRUNE_PARAMS = {
    "alpha": 0.12,
    "mu": 0.018,
    "dt": 0.35,
    "diff": 0.22,
}

FINAL_PARAMS = {
    "alpha": 0.08,
    "mu": 0.050,
    "dt": 0.28,
    "diff": 0.08,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize ARP conductance for different TSP layouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scenario",
        choices=["ring", "ring-core"],
        default="ring-core",
        help="City layout: outer octagon only or octagon plus inner core.",
    )
    parser.add_argument(
        "--inner-weight-start",
        type=float,
        default=0.45,
        help="Initial reinforcement weight for inner cities (ring-core only).",
    )
    parser.add_argument(
        "--inner-weight-final",
        type=float,
        default=0.05,
        help=(
            "Final reinforcement weight for inner cities after pruning phase "
            "(ring-core only). Set to 1.0 to see the persistent hub/spoke mesh."
        ),
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=600,
        help="Total animation frames.",
    )
    parser.add_argument(
        "--city-radius",
        type=float,
        default=40.0,
        help="Gaussian radius for activity fields.",
    )
    parser.add_argument(
        "--iterations-per-frame",
        type=int,
        default=8,
        help="ARP relaxation steps executed per animation frame.",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable cyan overlay of strongest paths (for speed/profiling).",
    )
    return parser.parse_args()


def nearest_neighbor_tour(cities: np.ndarray) -> tuple[list[int], float]:
    """Simple nearest neighbor TSP approximation for comparison."""
    n = len(cities)
    unvisited = set(range(n))
    tour = [0]
    unvisited.remove(0)

    while unvisited:
        current = tour[-1]
        nearest = min(unvisited, key=lambda i: np.sum((cities[current] - cities[i]) ** 2))
        tour.append(nearest)
        unvisited.remove(nearest)

    tour.append(0)  # Return to start

    length = 0.0
    for i in range(len(tour) - 1):
        length += float(np.linalg.norm(cities[tour[i]] - cities[tour[i + 1]]))
    return tour, length


def create_activity_field(
    cities: np.ndarray,
    city_radius: float,
) -> np.ndarray:
    """Build an activity field from provided city coordinates."""
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    field = np.zeros((H, W), dtype=np.float32)
    for cy, cx in cities:
        dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
        field += np.exp(-dist_sq / (2 * city_radius**2))
    return field


def step(G: np.ndarray, I: np.ndarray, alpha: float, mu: float, dt: float, diff: float) -> np.ndarray:
    """Single ARP update step with diffusion."""
    lap = (
        np.roll(G, 1, axis=0)
        + np.roll(G, -1, axis=0)
        + np.roll(G, 1, axis=1)
        + np.roll(G, -1, axis=1)
        - 4.0 * G
    )
    dG = alpha * np.abs(I) - mu * G + diff * lap
    return np.maximum(G + dt * dG, 0.0)


def extract_paths(G: np.ndarray, cities: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """Extract strong paths from the conductance field."""
    paths: list[tuple[int, int, float]] = []
    for i, (cy1, cx1) in enumerate(cities):
        for j in range(i + 1, len(cities)):
            cy2, cx2 = cities[j]
            ys = np.linspace(cy1, cy2, 50)
            xs = np.linspace(cx1, cx2, 50)
            samples = []
            for y, x in zip(ys, xs):
                yi, xi = int(y), int(x)
                if 0 <= yi < H and 0 <= xi < W:
                    samples.append(G[yi, xi])
            if samples:
                avg_strength = float(np.mean(samples))
                if avg_strength > threshold:
                    paths.append((i, j, avg_strength))
    return paths


def build_scenario(
    name: str,
    *,
    city_radius: float,
    inner_weight_start: float,
    inner_weight_final: float,
) -> dict:
    center_y, center_x = H // 2, W // 2
    radius = 220

    vertices = []
    midpoints = []
    for i in range(8):
        angle = 2 * np.pi * i / 8
        vertices.append([center_y + radius * np.sin(angle), center_x + radius * np.cos(angle)])
        mid_angle = 2 * np.pi * (i + 0.5) / 8
        midpoints.append(
            [center_y + radius * 0.85 * np.sin(mid_angle), center_x + radius * 0.85 * np.cos(mid_angle)]
        )

    cities = np.array(vertices + midpoints, dtype=np.float32)
    groups = [
        {
            "name": "outer",
            "indices": np.arange(len(cities)),
            "weight_start": 1.0,
            "weight_final": 1.0,
            "radius": city_radius,
        }
    ]
    description = "16 city octagon (8 vertices + 8 midpoints)."

    if name == "ring-core":
        inner_cities = []
        for i in range(4):
            angle = 2 * np.pi * i / 4
            inner_cities.append(
                [center_y + radius * 0.45 * np.sin(angle), center_x + radius * 0.45 * np.cos(angle)]
            )
        inner_cities = np.array(inner_cities, dtype=np.float32)
        cities = np.vstack([cities, inner_cities])

        outer_count = 16
        inner_indices = np.arange(outer_count, outer_count + len(inner_cities))
        groups = [
            {
                "name": "outer",
                "indices": np.arange(outer_count),
                "weight_start": 1.0,
                "weight_final": 1.0,
                "radius": city_radius,
            },
            {
                "name": "inner",
                "indices": inner_indices,
                "weight_start": inner_weight_start,
                "weight_final": inner_weight_final,
                "radius": city_radius * 0.9,
            },
        ]
        description = (
            "Outer octagon plus 4 inner cities. Inner weights fade from "
            f"{inner_weight_start:.2f} ➜ {inner_weight_final:.2f}."
        )

    return {
        "name": name,
        "cities": cities,
        "groups": groups,
        "city_radius": city_radius,
        "description": description,
    }


def interpolate_params(frame: int) -> dict[str, float]:
    if frame < FILL_FRAMES:
        return FILL_PARAMS
    if frame < FILL_FRAMES + RAMP_FRAMES:
        t = (frame - FILL_FRAMES) / RAMP_FRAMES
        return {k: (1.0 - t) * FILL_PARAMS[k] + t * PRUNE_PARAMS[k] for k in FILL_PARAMS}
    if frame < FILL_FRAMES + RAMP_FRAMES + FINAL_RAMP_FRAMES:
        t = (frame - FILL_FRAMES - RAMP_FRAMES) / FINAL_RAMP_FRAMES
        return {k: (1.0 - t) * PRUNE_PARAMS[k] + t * FINAL_PARAMS[k] for k in FILL_PARAMS}
    return FINAL_PARAMS


def weight_for_group(frame: int, group: dict) -> float:
    if frame < FILL_FRAMES + RAMP_FRAMES:
        return group["weight_start"]
    t = min(max((frame - FILL_FRAMES - RAMP_FRAMES) / FINAL_RAMP_FRAMES, 0.0), 1.0)
    return (1.0 - t) * group["weight_start"] + t * group["weight_final"]


def format_group_weights(groups: list[dict], weights: list[float]) -> str:
    parts = [f"{grp['name']}={w:.2f}" for grp, w in zip(groups, weights)]
    return ", ".join(parts)


def main() -> None:
    args = parse_args()

    scenario = build_scenario(
        args.scenario,
        city_radius=args.city_radius,
        inner_weight_start=args.inner_weight_start,
        inner_weight_final=args.inner_weight_final,
    )
    cities = scenario["cities"]
    num_cities = cities.shape[0]
    groups = scenario["groups"]

    # Precompute activity fields per group for fast blending
    group_fields = []
    for grp in groups:
        field = create_activity_field(cities[grp["indices"]], grp["radius"])
        group_fields.append(field)

    nn_tour, nn_length = nearest_neighbor_tour(cities)

    # Conductance state
    G = np.full((H, W), G_INIT_VALUE, dtype=np.float32)
    frame_counter = [0]
    G_history: list[float] = []

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 2, 1], hspace=0.3, wspace=0.3)

    # Conductance view
    ax1 = fig.add_subplot(gs[0:2, 0])
    im1 = ax1.imshow(G, cmap="inferno", vmin=0, vmax=max(1.5, G_INIT_VALUE * 1.1), origin="upper")
    ax1.set_title("ARP Conductance Field", fontsize=14, weight="bold")
    plt.colorbar(im1, ax=ax1, label="Conductance G")

    for idx, (cy, cx) in enumerate(cities):
        circle = Circle((cx, cy), 8, color="lime", ec="white", linewidth=2, zorder=10)
        ax1.add_patch(circle)
        ax1.text(cx, cy, f"{idx + 1}", color="black", fontsize=8, ha="center", va="center", weight="bold", zorder=11)

    path_collection = None
    if not args.no_overlay:
        path_collection = LineCollection([], colors="cyan", linewidths=2.5, alpha=0.85, zorder=9)
        ax1.add_collection(path_collection)

    # Activity field reference (outer + inner contributions start weights)
    blended_field = sum(grp["weight_start"] * field for grp, field in zip(groups, group_fields))
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(blended_field, cmap="viridis", vmin=0, vmax=1, origin="upper")
    ax2.set_title("Activity Field I (City Positions)", fontsize=12)
    plt.colorbar(im2, ax=ax2, label="Activity I")
    for idx, (cy, cx) in enumerate(cities):
        circle = Circle((cx, cy), 8, color="yellow", ec="black", linewidth=2, zorder=10)
        ax2.add_patch(circle)
        ax2.text(cx, cy, f"{idx + 1}", color="black", fontsize=7, ha="center", va="center", weight="bold", zorder=11)

    # Reference tour
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_xlim(0, W)
    ax3.set_ylim(H, 0)
    ax3.set_aspect("equal")
    ax3.set_facecolor("#f0f0f0")
    ax3.set_title(f"Reference: Nearest Neighbor Tour\nLength: {nn_length:.1f}", fontsize=12)
    for i in range(len(nn_tour) - 1):
        c1 = cities[nn_tour[i]]
        c2 = cities[nn_tour[i + 1]]
        ax3.plot([c1[1], c2[1]], [c1[0], c2[0]], "b-", linewidth=2, alpha=0.6)
    for idx, (cy, cx) in enumerate(cities):
        circle = Circle((cx, cy), 8, color="blue", ec="white", linewidth=2)
        ax3.add_patch(circle)
        ax3.text(cx, cy, f"{idx + 1}", color="white", fontsize=7, ha="center", va="center", weight="bold")

    # Stats panel
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis("off")
    stats_text = ax4.text(
        0.5,
        0.5,
        "",
        transform=ax4.transAxes,
        fontsize=11,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9),
    )

    def update(frame: int):
        nonlocal G
        frame_counter[0] += 1
        params = interpolate_params(frame_counter[0])

        weights = [weight_for_group(frame_counter[0], grp) for grp in groups]
        I_current = sum(w * field for w, field in zip(weights, group_fields))

        for _ in range(args.iterations_per_frame):
            G = step(G, I_current, params["alpha"], params["mu"], params["dt"], params["diff"])

        G_history.append(float(G.mean()))
        im1.set_array(G)

        g_mean = float(G.mean())
        g_max = float(G.max())
        g_std = float(G.std())

        strong_paths = extract_paths(G, cities, threshold=max(g_mean * 0.8, G_INIT_VALUE * 0.6))

        overlay_segments = []
        overlay_widths = []
        if path_collection is not None:
            overlay_threshold = max(G_INIT_VALUE * 0.65, g_mean * 1.05)
            strengths = [strength for (_, _, strength) in strong_paths if strength >= overlay_threshold]
            if strengths:
                s_min = overlay_threshold
                s_max = max(strengths)
                rng = max(s_max - s_min, 1e-6)
                for c1, c2, strength in strong_paths:
                    if strength >= overlay_threshold:
                        overlay_segments.append(
                            [
                                (cities[c1][1], cities[c1][0]),
                                (cities[c2][1], cities[c2][0]),
                            ]
                        )
                        overlay_widths.append(2.0 + 4.0 * (strength - s_min) / rng)
            path_collection.set_segments(overlay_segments)
            path_collection.set_linewidths(overlay_widths if overlay_segments else [0.0])

        stats_text.set_text(
            f"Frame: {frame_counter[0]:4d} | "
            f"G_mean: {g_mean:.4f} | G_max: {g_max:.4f} | G_std: {g_std:.4f} | "
            f"Strong Paths: {len(strong_paths):3d} | "
            f"Group weights: {format_group_weights(groups, weights)} | "
            f"α={params['alpha']:.3f} μ={params['mu']:.3f} diff={params['diff']:.3f}"
        )

        current_vmax = im1.get_clim()[1]
        if frame_counter[0] <= FILL_FRAMES:
            target_vmax = max(current_vmax, g_max * 1.05, G_INIT_VALUE * 1.05)
        else:
            target_vmax = max(G_INIT_VALUE * 0.5, g_mean * 1.8, g_max * 0.7)
            target_vmax = 0.85 * current_vmax + 0.15 * target_vmax
        im1.set_clim(0, target_vmax)

        if frame_counter[0] in [50, 100, 200, 400]:
            print(
                f"Frame {frame_counter[0]:4d}: G_mean={g_mean:.4f}, "
                f"G_max={g_max:.4f}, strong={len(strong_paths):3d}, weights={format_group_weights(groups, weights)}"
            )

    # Console summary
    print("=" * 80)
    print(f"ARP TSP SOLVER - scenario '{scenario['name']}'")
    print("=" * 80)
    print(scenario["description"])
    print(f"Cities: {num_cities}")
    print(f"Nearest Neighbor tour length: {nn_length:.2f} (baseline)")
    print(
        "Fill phase params: "
        f"α={FILL_PARAMS['alpha']}, μ={FILL_PARAMS['mu']}, Δt={FILL_PARAMS['dt']}, diffusion={FILL_PARAMS['diff']}"
    )
    print(
        "Prune phase params: "
        f"α={PRUNE_PARAMS['alpha']}, μ={PRUNE_PARAMS['mu']}, Δt={PRUNE_PARAMS['dt']}, diffusion={PRUNE_PARAMS['diff']}"
    )
    print(
        "Final phase params: "
        f"α={FINAL_PARAMS['alpha']}, μ={FINAL_PARAMS['mu']}, Δt={FINAL_PARAMS['dt']}, diffusion={FINAL_PARAMS['diff']}"
    )
    print(f"Initial conductance baseline G0 = {G_INIT_VALUE}")
    print()
    print("WATCH FOR:")
    print("  Phase 1 (~frames 0-50): flood the field, everything glows.")
    print("  Phase 2 (~50-200): diagonals decay, outer ring consolidates.")
    print("  Phase 3 (~200-350): loop stabilises, residual spokes fade.")
    print("  Phase 4 (~350+): final decay clears whatever still glows inside.")
    print("=" * 80)

    ani = animation.FuncAnimation(fig, update, frames=args.frames, interval=30, blit=False, repeat=False)
    plt.show()

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Final G_mean: {G.mean():.4f}")
    print(f"Final G_max: {G.max():.4f}")
    final_paths = extract_paths(G, cities, threshold=max(G.mean() * 0.6, G_INIT_VALUE * 0.4))
    print(f"Strong paths found: {len(final_paths)}")
    print(f"Reference (Nearest Neighbor) length: {nn_length:.2f}")
    print("\nTop 10 strongest paths:")
    for rank, (c1, c2, strength) in enumerate(sorted(final_paths, key=lambda x: x[2], reverse=True)[:10], start=1):
        dist = float(np.linalg.norm(cities[c1] - cities[c2]))
        print(f"  {rank:2d}. City {c1 + 1} ↔ City {c2 + 1}: strength={strength:.3f}, distance={dist:.1f}")


if __name__ == "__main__":
    main()
