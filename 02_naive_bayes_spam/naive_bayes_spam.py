import os
import re
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def tokenize(text):
    """Lowercase and split a message into alphabetic tokens."""
    return re.findall(r"[a-z]+", text.lower())


def load_sms_data():
    """Load the SMS Spam Collection dataset (label: 0=ham, 1=spam)."""
    messages = []
    labels = []
    path = os.path.join(DATA_DIR, "SMSSpamCollection")
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2:
                continue
            labels.append(1 if parts[0] == "spam" else 0)
            messages.append(parts[1])
    return messages, np.array(labels, dtype=int)


def build_vocabulary(messages, max_words=2500):
    """Build a word -> index dictionary using the most frequent words."""
    counts = Counter()
    for msg in messages:
        counts.update(tokenize(msg))
    vocab = [word for word, _ in counts.most_common(max_words)]
    return {word: i for i, word in enumerate(vocab)}, vocab


def vectorize(messages, word_to_idx):
    """Convert messages into a Bag-of-Words count matrix."""
    X = np.zeros((len(messages), len(word_to_idx)), dtype=float)
    for row, msg in enumerate(messages):
        for token in tokenize(msg):
            if token in word_to_idx:
                X[row, word_to_idx[token]] += 1.0
    return X


def compute_roc(y_true, scores):
    """Compute ROC curve points (FPR, TPR) and AUC using the trapezoidal rule."""
    thresholds = np.sort(np.unique(scores))[::-1]
    thresholds = np.concatenate([[thresholds[0] + 1.0], thresholds, [thresholds[-1] - 1.0]])

    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    fpr = np.zeros(len(thresholds))
    tpr = np.zeros(len(thresholds))
    for i, tau in enumerate(thresholds):
        preds = (scores >= tau).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        tpr[i] = tp / n_pos
        fpr[i] = fp / n_neg

    # Trapezoidal integration (works across all NumPy versions)
    auc = np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1]))
    return fpr, tpr, auc


def main():
    rng = np.random.default_rng(42)
    messages, y = load_sms_data()
    print(f"Loaded {len(messages)} SMS messages ({np.sum(y == 0)} ham, {np.sum(y == 1)} spam)")

    # Shuffled 80 / 20 train-test split
    perm = rng.permutation(len(messages))
    n_train = int(0.8 * len(messages))
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    train_msgs = [messages[i] for i in train_idx]
    test_msgs = [messages[i] for i in test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Build vocabulary on training messages only
    word_to_idx, vocab = build_vocabulary(train_msgs, max_words=2500)
    X_train = vectorize(train_msgs, word_to_idx)
    X_test = vectorize(test_msgs, word_to_idx)

    # Fit Multinomial Naive Bayes with Laplace smoothing (alpha = 1)
    alpha = 1.0
    V = len(vocab)
    prior_ham = np.mean(y_train == 0)
    prior_spam = np.mean(y_train == 1)

    word_counts_ham = np.sum(X_train[y_train == 0], axis=0)
    word_counts_spam = np.sum(X_train[y_train == 1], axis=0)

    theta_ham = (word_counts_ham + alpha) / (np.sum(word_counts_ham) + alpha * V)
    theta_spam = (word_counts_spam + alpha) / (np.sum(word_counts_spam) + alpha * V)

    # Log-posterior score ratio: log P(spam|x) - log P(ham|x)
    log_odds_words = np.log(theta_spam) - np.log(theta_ham)
    log_prior_ratio = np.log(prior_spam) - np.log(prior_ham)
    scores_test = X_test @ log_odds_words + log_prior_ratio

    # MAP classification corresponds to threshold 0 on the log-posterior ratio
    y_pred = (scores_test >= 0.0).astype(int)

    tp = np.sum((y_pred == 1) & (y_test == 1))
    tn = np.sum((y_pred == 0) & (y_test == 0))
    fp = np.sum((y_pred == 1) & (y_test == 0))
    fn = np.sum((y_pred == 0) & (y_test == 1))

    accuracy = (tp + tn) / len(y_test)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    fpr_map = fp / (fp + tn)
    tpr_map = recall

    fpr, tpr, auc = compute_roc(y_test, scores_test)

    print(f"Test accuracy:  {accuracy * 100:.2f}%")
    print(f"Spam precision: {precision * 100:.2f}%")
    print(f"Spam recall:    {recall * 100:.2f}%")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"ROC AUC:        {auc:.4f}")

    # Plot ROC curve and top indicative words
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"Naive Bayes (AUC = {auc:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random guess")
    axes[0].scatter([fpr_map], [tpr_map], color="crimson", s=60, zorder=5,
                    label=f"MAP point (FPR={fpr_map:.3f}, TPR={tpr_map:.3f})")
    axes[0].set_title("ROC Curve — SMS Spam Classification")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    # Top 10 spam and top 10 ham words by log-odds ratio
    top_spam_idx = np.argsort(log_odds_words)[-10:]
    top_ham_idx = np.argsort(log_odds_words)[:10]
    chosen_idx = np.concatenate([top_ham_idx, top_spam_idx])
    chosen_words = [vocab[i] for i in chosen_idx]
    chosen_vals = log_odds_words[chosen_idx]
    colors = ["forestgreen" if v < 0 else "crimson" for v in chosen_vals]

    axes[1].barh(chosen_words, chosen_vals, color=colors, alpha=0.85)
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_title("Most Indicative Words (Log-Odds Ratio)")
    axes[1].set_xlabel("log(P(w | spam) / P(w | ham))")
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "naive_bayes_roc.png")
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
