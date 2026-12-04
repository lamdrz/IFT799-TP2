import pandas as pd
from kmeans_Kernel import evaluate_kernel_kmeans_sentiment, plot_results
from histograms import histograms
from exploration import find_best_k

DATA_FILE = '../data/dataTp2.csv'
OUTPUT_DIR = '../output'
data = pd.read_csv(DATA_FILE)

FEATURES = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]
SENTIMENT_COL = "sentiment"

df = data[FEATURES].dropna()
df_full = data[FEATURES + [SENTIMENT_COL]].dropna()

if __name__ == "__main__":
    # histograms(df, bins=30, output_dir=f'{OUTPUT_DIR}/histograms', show=False)

    best_k_sil, best_k_ch, result = find_best_k(df)

    sample_size = 10000
    df_sample = df_full.sample(n=sample_size, random_state=42)

    metrics = evaluate_kernel_kmeans_sentiment(
        df_sub=df_sample[FEATURES],
        y_true=df_sample[SENTIMENT_COL].values,
        features=FEATURES,
        k=3,
        kernel="rbf",
        max_iter=100,
        random_state=42,
    )
    print(metrics)

    plot_results(metrics, save_path=f"{OUTPUT_DIR}/kernel_kmeans_k3.png")