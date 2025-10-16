import os
import pandas as pd
import itertools
import pickle
from collections import Counter
import joblib
from tqdm import tqdm

def get_dataframe(subset=True) -> pd.DataFrame:
    if subset:
        data_dir = "data\\interim\\news_subset.csv"
    else:
        data_dir = "data\\processed\\news.full.csv"

    if os.path.exists(data_dir):
        return pd.read_csv(data_dir)

    
    base_dir = "data\\raw"
    df = pd.read_csv(os.path.join(base_dir, "news_local.csv"))
    selected_labels = [
        "Sports", "Movies", "Technology", "Fashion & Style",
        "Health", "Art & Design", "Travel"
    ]

    df = df[df["label"].isin(selected_labels)]
    df = df[df["text"].notnull() & df["image"].notnull()]
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    df.to_csv("data\\processed\\news_full.csv")
    if subset:
        df = df.sample(n=2000, random_state=42)
        df.to_csv("data\\interim\\news_subset.csv")

    return df

