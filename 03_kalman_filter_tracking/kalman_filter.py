import json
import os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_trajectories(path):
    """Parse pedestrian (x, y) trajectories from an NDJSON tracking file."""
    tracks = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "track" not in item:
                continue
            t = item["track"]
            tracks[t["p"]].append((t["f"], t["x"], t["y"]))

    trajectories = {}
    for pid, pts in tracks.items():
        pts.sort(key=lambda r: r[0])
        frames = np.array([r[0] for r in pts], dtype=float)
        coords = np.array([[r[1], r[2]] for r in pts], dtype=float)
        trajectories[pid] = (frames, coords)
    return trajectories


def kalman_filter_step(y, mu_prev, sigma_prev, A, C, Q, R):
    """Run one predict + update step of the linear Kalman filter."""
    # Predict step
    mu_pred = A @ mu_prev
    sigma_pred = A @ sigma_prev @ A.T + Q

    # Innovation covariance and Kalman gain
    S = C @ sigma_pred @ C.T + R
    K = sigma_pred @ C.T @ np.linalg.inv(S)

    # Update step
    mu_est = mu_pred + K @ (y - C @ mu_pred)
    sigma_est = (np.eye(len(mu_prev)) - K @ C) @ sigma_pred
    return mu_est, sigma_est


def main():
    rng = np.random.default_rng(42)
    path = os.path.join(DATA_DIR, "crowds_students001_trackonly.ndjson")
    trajectories = load_trajectories(path)
    print(f"Loaded {len(trajectories)} pedestrian trajectories")

    # Select a clean, long trajectory with noticeable displacement
    best_pid = None
    best_len = 0
    for pid, (_, coords) in trajectories.items():
        if len(coords) > best_len and np.linalg.norm(coords[-1] - coords[0]) > 5.0:
            best_len = len(coords)
            best_pid = pid

    frames, true_pos = trajectories[best_pid]
    steps = len(true_pos)
    print(f"Selected trajectory ID {best_pid} with {steps} frames")

    # Constant-velocity state-space model: state = [x, y, vx, vy]
    delta = 1.0
    A = np.array([
        [1.0, 0.0, delta, 0.0],
        [0.0, 1.0, 0.0, delta],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    C = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])

    sigma_R = 0.5
    sigma_Q = 0.08
    R = (sigma_R ** 2) * np.eye(2)
    Q = (sigma_Q ** 2) * np.eye(4)

    # Simulate noisy position observations
    obs_pos = true_pos + rng.normal(0.0, sigma_R, size=true_pos.shape)

    # Initialize state from the first observation
    mu = np.array([obs_pos[0, 0], obs_pos[0, 1], 0.0, 0.0])
    sigma = np.eye(4)

    filtered_pos = np.zeros_like(true_pos)
    filtered_pos[0] = mu[:2]

    for t in range(1, steps):
        mu, sigma = kalman_filter_step(obs_pos[t], mu, sigma, A, C, Q, R)
        filtered_pos[t] = mu[:2]

    # Compare Euclidean position RMSE
    rmse_obs = np.sqrt(np.mean(np.sum((obs_pos - true_pos) ** 2, axis=1)))
    rmse_kf = np.sqrt(np.mean(np.sum((filtered_pos - true_pos) ** 2, axis=1)))
    reduction = (1.0 - rmse_kf / rmse_obs) * 100

    print(f"Noisy observation RMSE: {rmse_obs:.4f} m")
    print(f"Kalman filter RMSE:     {rmse_kf:.4f} m ({reduction:.1f}% reduction)")

    # 3-panel visualization
    time_idx = np.arange(steps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    axes[0].plot(true_pos[:, 0], true_pos[:, 1], color="black", lw=2, label="True path")
    axes[0].scatter(obs_pos[:, 0], obs_pos[:, 1], color="crimson", s=16, alpha=0.55, label="Noisy obs")
    axes[0].plot(filtered_pos[:, 0], filtered_pos[:, 1], color="steelblue", lw=2, label="Kalman filter")
    axes[0].set_title("2D Pedestrian Trajectory")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time_idx, true_pos[:, 0], color="black", lw=2, label="True x")
    axes[1].scatter(time_idx, obs_pos[:, 0], color="crimson", s=12, alpha=0.55, label="Noisy x")
    axes[1].plot(time_idx, filtered_pos[:, 0], color="steelblue", lw=2, label="Filtered x")
    axes[1].set_title("x Coordinate Over Time")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("x (m)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time_idx, true_pos[:, 1], color="black", lw=2, label="True y")
    axes[2].scatter(time_idx, obs_pos[:, 1], color="crimson", s=12, alpha=0.55, label="Noisy y")
    axes[2].plot(time_idx, filtered_pos[:, 1], color="steelblue", lw=2, label="Filtered y")
    axes[2].set_title(f"y Coordinate (RMSE: {rmse_obs:.2f} → {rmse_kf:.2f} m)")
    axes[2].set_xlabel("Time step")
    axes[2].set_ylabel("y (m)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "kalman_tracking.png")
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
