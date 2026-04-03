import os
import pandas as pd
from huggingface_hub import hf_hub_download

token = os.getenv("HF_TOKEN")

# dic_path = hf_hub_download(
#     repo_id="ruzivo/limbum_english_sentences", 
#     repo_type="dataset",
#     filename="english_limbum_dictionary.tsv"
#     )

# nt_path =hf_hub_download(
#     repo_id="ruzivo/english_limbum_new_testament", 
#     repo_type="dataset",
#     filename="english_limbum_new_testament.tsv"
#     )

# # Load into pandas
# df_dic = pd.read_csv(dic_path, sep="\t")
# df_nt = pd.read_csv(nt_path, sep="\t")

# # Inspect first 5 rows
# print("\nDictionary dataset:")
# print(df_dic.head())

# print("\nNew Testament dataset:")
# print(df_nt.head())

# # Ensure folder exists
# os.makedirs("data/raw", exist_ok=True)

# # Save locally
# df_dic.to_csv("data/raw/limbum_dictionary.tsv", sep="\t", index=False)
# df_nt.to_csv("data/raw/new_testament.tsv", sep="\t", index=False)


def download_and_load(repo_id, filename):
    print(f"\nDownloading {filename} from {repo_id}...")

    path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename
    )

    df = pd.read_csv(path, sep="\t")

    print("Columns:", df.columns.tolist())
    print(df.head())

    return df


def main():
    # limbum dictionaly dataset
    df_dic = download_and_load(
        "ruzivo/limbum_english_sentences",
        "english_limbum_dictionary.tsv"
    )

    # limbum new testament dataet
    df_nt = download_and_load(
        "ruzivo/english_limbum_new_testament",
        "english_limbum_new_testament.tsv"
    )

    # Ensure folder exists
    os.makedirs("data/raw", exist_ok=True)

    # Save data to locally.
    df_dic.to_csv("data/raw/limbum_dictionary.tsv", sep="\t", index=False)
    df_nt.to_csv("data/raw/new_testament.tsv", sep="\t", index=False)

    print("\nDatasets saved successfully.")


if __name__ == "__main__":
    main()