import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.preprocessing import StandardScaler


class KernelKMeans:

  def __init__(self, n_clusters=3, kernel="rbf", gamma=None, degree=3, coef0=1.0, max_iter=100, tol=1e-4, n_init=5, random_state=42,):
    self.n_clusters = n_clusters
    self.kernel = kernel
    self.gamma = gamma
    self.degree = degree
    self.coef0 = coef0
    self.max_iter = max_iter
    self.tol = tol
    self.n_init = n_init
    self.random_state = random_state

  def _kernel_matrix(self, X):
    if self.kernel == "rbf":
      gamma = self.gamma
      if gamma is None:
        gamma = 1.0 / (X.shape[1] * max(X.var(), 1e-12))
      return rbf_kernel(X, gamma=gamma)
    
    if self.kernel == "poly":
      gamma = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
      return polynomial_kernel(
          X, degree=self.degree, gamma=gamma, coef0=self.coef0
      )
    raise ValueError("Noyau non supporté. Utiliser 'rbf' ou 'poly'.")

  def _distances(self, K, k_diag, labels):
    n = K.shape[0]
    H = np.zeros((n, self.n_clusters))
    H[np.arange(n), labels] = 1.0
    sizes = H.sum(axis=0)
    safe = np.maximum(sizes, 1.0)
    KH = K @ H
    intra = np.einsum("ik,ik->k", H, KH) / safe**2
    dist = k_diag[:, None] - 2.0 * KH / safe + intra[None, :]
    dist[:, sizes == 0] = np.inf
    return dist

  def _init_labels(self, K, k_diag, rng):
    n = K.shape[0]
    centers = [int(rng.integers(n))]
    d2 = np.maximum(k_diag + k_diag[centers[0]] - 2.0 * K[:, centers[0]], 0.0)
    for _ in range(1, self.n_clusters):
      total = d2.sum()
      c = int(rng.choice(n, p=d2 / total)) if total > 0 else int(rng.integers(n))
      centers.append(c)
      d2 = np.minimum(d2, np.maximum(k_diag + k_diag[c] - 2.0 * K[:, c], 0.0))
    D = k_diag[:, None] + k_diag[centers][None, :] - 2.0 * K[:, centers]
    return D.argmin(axis=1)

  def _single_run(self, K, k_diag, rng):
    n, k = K.shape[0], self.n_clusters
    labels = self._init_labels(K, k_diag, rng)

    for _ in range(self.max_iter):
      dist = self._distances(K, k_diag, labels)
      new_labels = dist.argmin(axis=1)

      counts = np.bincount(new_labels, minlength=k)
      for c in np.where(counts == 0)[0]:
        d_own = dist[np.arange(n), new_labels].copy()
        d_own[counts[new_labels] <= 1] = -np.inf
        far = int(np.argmax(d_own))
        counts[new_labels[far]] -= 1
        new_labels[far] = c
        counts[c] = 1

      changed = np.mean(new_labels != labels)
      labels = new_labels
      if changed <= self.tol:
        break

    dist = self._distances(K, k_diag, labels)
    return labels, dist[np.arange(n), labels].sum()

  def fit_predict(self, X):
    K = self._kernel_matrix(X)
    k_diag = np.diag(K).copy()
    rng = np.random.default_rng(self.random_state)

    best_labels, best_inertia = None, np.inf
    for _ in range(self.n_init):
      labels, inertia = self._single_run(K, k_diag, rng)
      if inertia < best_inertia:
        best_labels, best_inertia = labels, inertia

    self.labels_ = best_labels
    self.inertia_ = best_inertia
    return best_labels


def evaluate_kernel_kmeans_sentiment(df_sub, y_true, features, k=3, kernel="rbf", max_iter=100, random_state=42):
  X = StandardScaler().fit_transform(df_sub[features].values)
  y_arr = np.asarray(y_true)

  clusters = KernelKMeans(n_clusters=k, kernel=kernel, max_iter=max_iter, random_state=random_state).fit_predict(X)

  mapping = pd.Series(y_arr).groupby(clusters).agg(lambda s: s.mode().iloc[0])
  y_pred = mapping.loc[clusters].to_numpy()
  print("Mapping cluster -> classe majoritaire :", mapping.to_dict())

  classes = np.unique(y_arr)
  prec, rec, f1, _ = precision_recall_fscore_support(
      y_arr, y_pred, labels=classes, zero_division=0
  )
  return pd.DataFrame(
      {"Précision": prec, "Rappel": rec, "F1 Score": f1}, index=classes
  ).round(2)


def plot_results(metrics, save_path=None, show=True):
  ax = metrics.plot(kind="bar", figsize=(7, 4), rot=0)
  ax.set_xlabel("Classe de sentiment")
  ax.set_ylabel("Score")
  ax.set_ylim(0, 1)
  ax.set_title("Kernel K-means : Précision, Rappel et F1 par classe")
  plt.tight_layout()
  if save_path:
    plt.savefig(save_path, dpi=150)
  if show:
    plt.show()
  plt.close()