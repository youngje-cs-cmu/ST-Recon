import pickle
import numpy as np
from safetensors.torch import load_file

base = "/grogu/user/mprabhud/huggingface/hub/models--ctheodoris--Geneformer/snapshots/ad8f66dfcda3ebbd148d916c01f31339c5b95a15"

# gene symbol → Ensembl ID
with open(f"{base}/geneformer/gene_name_id_dict_gc104M.pkl", "rb") as f:
    gene_name_to_ensembl = pickle.load(f)

# Ensembl ID → token index
with open(f"{base}/geneformer/token_dictionary_gc104M.pkl", "rb") as f:
    ensembl_to_token = pickle.load(f)
print(f"Token dict size: {len(ensembl_to_token)}")
print(f"Sample: {list(ensembl_to_token.items())[:3]}")

# embedding matrix
weights    = load_file(f"{base}/Geneformer-V1-10M/model.safetensors")
emb_matrix = weights["bert.embeddings.word_embeddings.weight"].numpy()
print(f"Embedding matrix: {emb_matrix.shape}")

# load your genes
with open("MERFISH_HUMAN_CANCER_GENES.txt") as f:
    gene_names = [line.strip() for line in f if line.strip()]

# extract: symbol → ensembl → token idx → embedding
embeddings = []
found, missing = [], []

for gene in gene_names:
    ensembl = gene_name_to_ensembl.get(gene)
    token_idx = ensembl_to_token.get(ensembl) if ensembl else None

    if token_idx is not None:
        embeddings.append(emb_matrix[token_idx])
        found.append(gene)
    else:
        embeddings.append(emb_matrix.mean(axis=0))
        missing.append(gene)

embeddings = np.stack(embeddings).astype(np.float32)

print(f"\nFound:   {len(found)} / {len(gene_names)}")
print(f"Missing: {missing}")
print(f"Shape: {embeddings.shape}")
print(f"Range: [{embeddings.min():.3f}, {embeddings.max():.3f}]")

np.save("geneformer_embeddings.npy", embeddings)
print("Saved → geneformer_embeddings.npy")