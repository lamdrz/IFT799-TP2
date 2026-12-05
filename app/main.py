import pandas as pd
from kmeans_Kernel import evaluate_kernel_kmeans_sentiment, plot_results
from histograms import histograms
from exploration import evaluate_clusters, find_best_k, k_means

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
    # 2.1
    histograms(df, bins=30, output_dir='../output/histograms', show=False)
    
    # 2.2 scores best k
    best_k_sil, best_k_ch, result = find_best_k(df)

    # 2.2 evaluation
    k3 = k_means(3, df)
    evaluate_clusters(data['sentiment'], k3['labels'], 3)

    # 2.2 amelioration
    df_wo_sadness_fear = df[["valence_intensity", "anger_intensity", "happiness_intensity"]]
    k3_wo_sadness_fear = k_means(3, df_wo_sadness_fear)
    evaluate_clusters(data['sentiment'], k3_wo_sadness_fear['labels'], 3)

    # 2.3 kernel kmeans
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