# run_late_fusion.py
import numpy as np
from src.models.late_fusion_pipeline import LateFusionPipeline

# Qui dovresti caricare i tuoi embeddings testuali e immagini e le etichette
# Per esempio, se li hai salvati come file numpy .npy o csv
# Sostituisci queste righe con il tuo caricamento dati reale

txt_emb = np.load("data/txt_embeddings.npy")   # esempio
img_emb = np.load("data/img_embeddings.npy")   # esempio
labels = np.load("data/labels.npy")             # esempio

pipeline = LateFusionPipeline(txt_emb, img_emb, labels)
results = pipeline.late_fusion_stratified()

print("Risultati late fusion:")
for key, metric in results.items():
    print(f"\nMetriche per {key}:")
    print(metric.to_dataframe())
