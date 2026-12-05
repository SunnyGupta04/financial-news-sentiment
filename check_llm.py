import glob

import pandas as pd


def label(s):
    return "positive" if s > 0.05 else "negative" if s < -0.05 else "neutral"


for path in sorted(glob.glob("llm_cache/*.csv")):
    df = pd.read_csv(path).dropna(subset=["llm_score"])
    agree = (df["llm_score"].map(label) == df["sentiment"].map(label)).mean()
    print(f"{path}: n={len(df)} average={df['llm_score'].mean():+.3f} agreement={agree:.0%}")
    