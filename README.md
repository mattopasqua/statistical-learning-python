# Statistical Learning & Signal Filtering in Python

Three small, self-contained Python projects implemented from scratch using only `NumPy`, `SciPy`, `Matplotlib`, and the Python standard library. They were adapted from coursework in the **Statistical Learning and Neural Networks** course during my MSc in Physics of Complex Systems at Politecnico di Torino.

The goal is clear, readable code where the math behind each method is easy to follow.

## Projects

### 1. Hyperspectral Image PCA & LDA (`01_hyperspectral_pca/pca_indian_pines.py`)
- Uses the **Indian Pines** hyperspectral dataset (220 spectral bands, classes *4 — Corn* and *14 — Woods*, 1,502 samples total).
- Fits PCA on the training set via covariance eigendecomposition (`np.linalg.eigh`), computes test reconstruction MSE for different numbers of components $K$, and compares a regularized 2-class Linear Discriminant Analysis (LDA) classifier on top-$K$ PCA features versus $K$ random spectral bands.
- **Key results (75/25 split):**
  - Top 3 principal components explain **94.77%** of the variance.
  - Reconstruction MSE drops from **692,720.6** ($K = 10$) to **56,551.9** ($K = 50$).
  - Regularized LDA reaches **100.0%** test accuracy with just $K = 5$ PCA components (and with all 220 bands).

![PCA on Indian Pines](figures/pca_indian_pines.png)

### 2. Multinomial Naive Bayes Spam Classifier (`02_naive_bayes_spam/naive_bayes_spam.py`)
- Uses the **SMS Spam Collection** dataset (5,574 messages: 4,827 ham, 747 spam).
- Builds a 2,500-word Bag-of-Words vocabulary strictly from the training split and implements Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1$) in log-space.
- Computes test metrics, the full ROC curve, AUC (trapezoidal rule), and the most indicative spam/ham words by log-odds ratio.
- **Key results (80/20 split):**
  - Test accuracy: **98.48%**
  - Spam precision: **93.48%** | Spam recall: **94.16%**
  - Confusion matrix: `TN = 969, FP = 9, FN = 8, TP = 129`
  - ROC AUC: **0.9830**

![Naive Bayes ROC and top words](figures/naive_bayes_roc.png)

### 3. 2D Pedestrian Tracking with a Kalman Filter (`03_kalman_filter_tracking/kalman_filter.py`)
- Uses pedestrian trajectories from the **TrajNet / Crowds Students** dataset (`crowds_students001_trackonly.ndjson`, 415 trajectories).
- Simulates noisy position observations ($\sigma_R = 0.5\text{ m}$) on trajectory ID 167 (240 frames) and runs a constant-velocity linear Kalman filter (state $[x, y, v_x, v_y]$) to recover the path.
- **Key results:**
  - Noisy observation RMSE: **0.6795 m**
  - Kalman filter RMSE: **0.4037 m** (**40.6% reduction**)

![Kalman filter tracking](figures/kalman_tracking.png)

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run any script from the repository root:

```bash
python 01_hyperspectral_pca/pca_indian_pines.py
python 02_naive_bayes_spam/naive_bayes_spam.py
python 03_kalman_filter_tracking/kalman_filter.py
```

All figures are saved to `figures/`.
