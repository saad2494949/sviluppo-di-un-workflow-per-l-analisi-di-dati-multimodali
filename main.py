from src import models, utils
import datetime

def main():
    SUBSET = True
    TXT_EMB_DIR = "data\\processed\\bert_text_embeddings.pt"
    IMG_EMB_DIR = "data\\processed\\vit_image_embeddings.pt"
    OUT_DIR = "out"
    DATE = datetime.datetime.now().strftime("%Y-%m-%d")

    # Load data
    df = utils.get_dataframe(SUBSET)

    # Load embedding models
    text_embedder = models.BertEmbedder(data=df["text"])
    image_embedder = models.VitEmbedder(data=df["image"])

    # Create and save embeddings
    text_embedder.create_embeddings(output_file=TXT_EMB_DIR)
    image_embedder.create_embeddings(output_file=IMG_EMB_DIR)

    # Load embeddings
    txt_embeddings = text_embedder.get_embeddings()
    img_embeddings = image_embedder.get_embeddings()

    # ----------------------------------- Early Fusion -----------------------------------
    print("Early fusion pipeline")
    early_fusion = models.EarlyFusionPipeline(txt_embeddings, img_embeddings, df["label"])
    early_fusion_results = early_fusion.early_fusion_stratified()
    early_fusion_results.to_dataframe().to_csv(f"{OUT_DIR}\\early_fusion.csv")
    print(f"Early fusion results saved to {OUT_DIR}\\early_fusion.csv")

    # ----------------------------------- Late Fusion -----------------------------------
    print("Late fusion pipeline")
    late_fusion = models.LateFusionPipeline(txt_embeddings, img_embeddings, df["label"])
    late_fusion_results = late_fusion.late_fusion_stratified()

    for key, results in late_fusion_results.items():
     results.to_dataframe().to_csv(f"{OUT_DIR}\\late_fusion_{key}.csv")

    late_fusion_meta_results = late_fusion.late_fusion_meta()
    late_fusion_meta_results.to_dataframe().to_csv(f"{OUT_DIR}\\{DATE}_late_fusion_meta.csv")
    print(f"Late fusion results saved to {OUT_DIR}")

if __name__ == "__main__":
    main()
