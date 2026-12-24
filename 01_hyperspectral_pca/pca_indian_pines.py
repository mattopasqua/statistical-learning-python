import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_two_classes(class_a=4, class_b=14):
    """Load Indian Pines hyperspectral image and extract two labeled classes."""
    img = scipy.io.loadmat(os.path.join(DATA_DIR, "Indian_pines.mat"))["indian_pines"].astype(float)
    gt = scipy.io.loadmat(os.path.join(DATA_DIR, "Indian_pines_gt.mat"))["indian_pines_gt"]

    X_a = img[gt == class_a]
    X_b = img[gt == class_b]
    X = np.vstack([X_a, X_b])
    y = np.concatenate([np.zeros(len(X_a), dtype=int), np.ones(len(X_b), dtype=int)])
    return X, y


def fit_pca(X_train):
    """Compute PCA eigenvectors and eigenvalues using covariance decomposition."""
    mean = np.mean(X_train, axis=0)
    X_centered = X_train - mean
    cov = (X_centered.T @ X_centered) / len(X_centered)

    # eigh is tailored for symmetric matrices and returns real eigenvalues
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    return mean, eigenvalues[idx], eigenvectors[:, idx]


def fit_predict_lda(X_train, y_train, X_test, reg=1e-3):
    """Simple regularized 2-class Linear Discriminant Analysis from scratch."""
    X0 = X_train[y_train == 0]
    X1 = X_train[y_train == 1]

    mu0 = np.mean(X0, axis=0)
    mu1 = np.mean(X1, axis=0)

    # Pooled covariance matrix with small ridge term for numerical stability
    S0 = (X0 - mu0).T @ (X0 - mu0)
    S1 = (X1 - mu1).T @ (X1 - mu1)
    sigma = (S0 + S1) / (len(X_train) - 2)
    scale = np.trace(sigma) / sigma.shape[0] if sigma.shape[0] > 0 else 1.0
    sigma_reg = sigma + reg * max(scale, 1.0) * np.eye(sigma.shape[0])

    w = np.linalg.solve(sigma_reg, mu1 - mu0)
    midpoint = 0.5 * (mu0 + mu1)
    scores = (X_test - midpoint) @ w
    return (scores >= 0).astype(int)


def main():
    rng = np.random.default_rng(42)
    X, y = load_two_classes(class_a=4, class_b=14)
    print(f"Loaded Indian Pines classes 4 (Corn) and 14 (Woods): {X.shape[0]} samples, {X.shape[1]} bands")

    # 75 / 25 train-test split
    perm = rng.permutation(len(X))
    n_train = int(0.75 * len(X))
    train_idx, test_idx = perm[:n_train], perm[n_train:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Fit PCA on training set only
    mean, eigvals, eigvecs = fit_pca(X_train)
    X_train_c = X_train - mean
    X_test_c = X_test - mean

    # Explained variance ratio and reconstruction MSE on test set
    k_values = np.array([1, 2, 3, 5, 10, 15, 20, 30, 50, 80, 120, 160, 220])
    mse_values = []
    pca_acc = []
    rand_acc = []

    n_rand_trials = 10
    for k in k_values:
        Vk = eigvecs[:, :k]
        Z_train = X_train_c @ Vk
        Z_test = X_test_c @ Vk

        X_test_rec = Z_test @ Vk.T
        mse = np.mean(np.sum((X_test_c - X_test_rec) ** 2, axis=1))
        mse_values.append(mse)

        preds = fit_predict_lda(Z_train, y_train, Z_test)
        pca_acc.append(np.mean(preds == y_test))

        # Average accuracy over several random subsets of K spectral bands
        trial_accs = []
        for _ in range(n_rand_trials):
            cols = rng.choice(X.shape[1], size=k, replace=False)
            p_rand = fit_predict_lda(X_train[:, cols], y_train, X_test[:, cols])
            trial_accs.append(np.mean(p_rand == y_test))
        rand_acc.append(np.mean(trial_accs))

    full_preds = fit_predict_lda(X_train, y_train, X_test)
    full_acc = np.mean(full_preds == y_test)
    var_top3 = np.sum(eigvals[:3]) / np.sum(eigvals) * 100

    print(f"Variance explained by top 3 PCs: {var_top3:.2f}%")
    print(f"Full 220-band LDA accuracy: {full_acc * 100:.2f}%")
    print(f"PCA (K=5) LDA accuracy:     {pca_acc[3] * 100:.2f}% | Random (K=5): {rand_acc[3] * 100:.2f}%")
    print(f"PCA (K=20) LDA accuracy:    {pca_acc[6] * 100:.2f}% | Random (K=20): {rand_acc[6] * 100:.2f}%")
    print(f"Reconstruction MSE (K=10):  {mse_values[4]:.1f} | (K=50): {mse_values[8]:.1f}")

    # Create 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    axes[0].plot(k_values, mse_values, "o-", color="crimson", lw=2, markersize=4)
    axes[0].set_title("Test Reconstruction MSE vs K")
    axes[0].set_xlabel("Number of PCA components K")
    axes[0].set_ylabel("Mean Squared Error")
    axes[0].grid(True, alpha=0.3)

    bands = np.arange(1, X.shape[1] + 1)
    for i, color in enumerate(["steelblue", "darkorange", "forestgreen"]):
        axes[1].plot(bands, eigvecs[:, i], color=color, lw=1.5, label=f"PC {i+1}")
    axes[1].set_title(f"Top 3 Principal Components ({var_top3:.1f}% var)")
    axes[1].set_xlabel("Spectral band index")
    axes[1].set_ylabel("Loading")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(k_values, np.array(pca_acc) * 100, "o-", color="steelblue", lw=2, markersize=4, label="Top-K PCA + LDA")
    axes[2].plot(k_values, np.array(rand_acc) * 100, "s--", color="gray", lw=1.5, markersize=4, label="Random K bands + LDA")
    axes[2].axhline(full_acc * 100, color="black", linestyle=":", lw=1.5, label=f"All 220 bands ({full_acc*100:.1f}%)")
    axes[2].set_title("Classification Accuracy vs K")
    axes[2].set_xlabel("Number of features K")
    axes[2].set_ylabel("Test accuracy (%)")
    axes[2].set_ylim(50, 102)
    axes[2].legend(loc="lower right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "pca_indian_pines.png")
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
