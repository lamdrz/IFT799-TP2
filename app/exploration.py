import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, classification_report, precision_recall_fscore_support, silhouette_score
import matplotlib.pyplot as plt


def k_means(k, X):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    sil_score = silhouette_score(X, labels)
    ch_score = calinski_harabasz_score(X, labels)

    print(f"Silhouette Score: {sil_score}\nCalinski-Harabasz Score: {ch_score}")
    return {
        "labels": labels,
        "silhouette": sil_score,
        "calinski": ch_score,
    }


def find_best_k(X, k_range=list(range(3, 11)), show=True):
    result = {}
    for k in k_range:
        print(f"k={k}")
        result[k] = k_means(k, X)

    best_k_sil = max(result, key=lambda k: result[k]["silhouette"])
    best_k_ch = max(result, key=lambda k: result[k]["calinski"])

    print(f"Best k (Silhouette Score): {best_k_sil} ({result[best_k_sil]['silhouette']})")
    print(f"Best k (Calinski-Harabasz Score): {best_k_ch} ({result[best_k_ch]['calinski']})")

    if show:
        k_values = list(result.keys())
        fig, ax1 = plt.subplots()
        ch_line, = ax1.plot(k_values, [result[k]["calinski"] for k in k_values], marker="o", color="tab:blue", label="CH")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Calinski-Harabasz")
        ax1.set_xticks(k_values)
        ax1.grid(True)

        ax2 = ax1.twinx()
        silhouette_line, = ax2.plot(k_values, [result[k]["silhouette"] for k in k_values], marker="o", color="tab:orange", label="Silhouette")
        ax2.set_ylabel("Silhouette")

        ax1.set_title("Scores en fonction de K")
        ax1.legend([ch_line, silhouette_line], [ch_line.get_label(), silhouette_line.get_label()])
        plt.savefig("../output/scores_sil_ch_kmeans.png")
        plt.show()

    return best_k_sil, best_k_ch, result


def evaluate_clusters(y_true, labels, k):
    classes = np.array([-1, 0, 1])
    cont = np.zeros((len(classes), k), dtype=int)
    for i, c in enumerate(classes):
        for j in range(k):
            cont[i, j] = np.sum((y_true == c) & (labels == j))

    cluster_to_class = {}
    if k == 3:
        row_index, col_index = linear_sum_assignment(-cont)
        for r, c in zip(row_index, col_index):
            cluster_to_class[c] = classes[r]
    else:
        pass

    y_pred = np.array([cluster_to_class[label] for label in labels])

    print("Classification Report:")
    print(classification_report(y_true, y_pred, labels=classes))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)

    print(f"Precision: {precision}\nRecall: {recall}\nF1-score: {f1}")
