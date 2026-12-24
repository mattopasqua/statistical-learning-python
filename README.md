# Statistical Learning in Python

Three small Python scripts adapted from the Statistical Learning and Neural Networks labs at Politecnico di Torino. They only use `NumPy`, `SciPy`, `Matplotlib` and the standard library.

## 1. PCA and LDA on Indian Pines (`01_hyperspectral_pca/pca_indian_pines.py`)

Uses the Indian Pines hyperspectral dataset (220 bands, classes 4 = Corn and 14 = Woods, 1,502 pixels total, 75/25 split). PCA is computed from the training covariance matrix with `np.linalg.eigh`, then a simple regularized 2-class LDA classifier is tested on the top $K$ PCs vs $K$ random bands.

- Top 3 PCs explain 94.77% of the variance.
- Test reconstruction MSE drops from `692,720.6` ($K = 10$) to `56,551.9` ($K = 50$).
- LDA gets 100.0% test accuracy already with $K = 5$ PCA components (and with all 220 bands).

![PCA on Indian Pines](figures/pca_indian_pines.png)

## 2. Naive Bayes SMS spam filter (`02_naive_bayes_spam/naive_bayes_spam.py`)

Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1$) in log-space on the SMS Spam Collection (5,574 messages: 4,827 ham, 747 spam, 80/20 split). The 2,500-word vocabulary is built only from the training set.

- Test accuracy: `98.48%`
- Spam precision: `93.48%`, recall: `94.16%`
- Confusion matrix: `TN = 969, FP = 9, FN = 8, TP = 129`
- ROC AUC: `0.9830`

![Naive Bayes ROC and top words](figures/naive_bayes_roc.png)

## 3. 2D Kalman filter (`03_kalman_filter_tracking/kalman_filter.py`)

Constant-velocity linear Kalman filter (state $[x, y, v_x, v_y]$) on pedestrian trajectories from `crowds_students001_trackonly.ndjson` (415 tracks). Gaussian noise ($\sigma_R = 0.5\text{ m}$) is added to trajectory ID 167 (240 frames) and filtered back out.

- Noisy observations RMSE: `0.6795 m`
- Filtered RMSE: `0.4037 m` (40.6% lower)

![Kalman filter tracking](figures/kalman_tracking.png)

## Setup and usage

```bash
pip install -r requirements.txt
python 01_hyperspectral_pca/pca_indian_pines.py
python 02_naive_bayes_spam/naive_bayes_spam.py
python 03_kalman_filter_tracking/kalman_filter.py
```

Figures are written to `figures/`.
