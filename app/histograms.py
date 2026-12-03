from itertools import combinations
import os
import matplotlib.pyplot as plt

def histograms(df, output_dir, bins=30, show=True):
    pairs = list(combinations(df.columns, 2))

    for col1, col2 in pairs:
        fig, ax = plt.subplots(figsize=(12, 5))

        min_val = df[[col1, col2]].min().min()
        max_val = df[[col1, col2]].max().max()

        ax.hist(df[col1],
            bins=bins,
            range=(min_val, max_val),
            alpha=0.55,
            label=col1
        )
        ax.hist(df[col2],
            bins=bins,
            range=(min_val, max_val),
            alpha=0.55,
            label=col2
        )
        ax.set_title(f"Distribution conjointe de {col1} et {col2}")
        ax.set_xlabel("Valeur")
        ax.set_ylabel("Fréquence")
        ax.legend()
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(f"{output_dir}/10{col1}_{col2}_histogram.png")
        if show:
            plt.show()