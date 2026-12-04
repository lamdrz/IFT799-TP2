import pandas as pd
from histograms import histograms
from exploration import evaluate_clusters, find_best_k, k_means

DATA_FILE = '../data/dataTp2.csv'
data = pd.read_csv(DATA_FILE)

FEATURES =[
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity"
]
df = data[FEATURES].dropna()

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

