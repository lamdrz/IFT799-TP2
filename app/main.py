import pandas as pd
from histograms import histograms
from exploration import find_best_k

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
    # histograms(df, bins=30, output_dir='../output/histograms', show=False)
    
    best_k_sil, best_k_ch, result = find_best_k(df)