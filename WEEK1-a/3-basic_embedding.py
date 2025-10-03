from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt

# Load a pre-trained sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Dog",
    "Puppy",
    "Cat",
    "kitten",
    "Cricket",
    "Wicket-keeper",
]

# Calculate embeddings by calling model.encode()
embeddings = model.encode(sentences, normalize_embeddings=True)
print(embeddings.shape) # 384 dimensions

# print(embeddings[0])


# print("Top 5 embeddings:")
# for i in range(min(5,len(sentences))):
#     print(f"Sentence {i+1}: '{sentences[i]}'")
#     print(f"Embedding shape: {embeddings[i].shape}")
#     print(f"First 10 dimensions: {embeddings[i][:10]}")

# 2D for plotting (PCA)
xy = PCA(n_components = 2).fit_transform(embeddings)
for s,(x,y) in zip(sentences, xy):
    print(f"{x:+.2f}\t{y:+.2f}\t{s}")

# Plot the embeddings
plt.figure(figsize=(10,8))
plt.scatter(xy[:, 0], xy[:, 1], c='blue', s=100, alpha=0.7)

# Add labels for each point 
for i, sentence in enumerate(sentences):
    plt.annotate(sentence, (xy[i,0], xy[i,1]),
                 xytext=(5,5), textcoords='offset points',
                 fontsize=12, fontweight='bold')

plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('Word Embeddings Visualization (PCA)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Cosine similarity examples
def cos(a,b): return float(np.dot(a,b))

print(cos(embeddings[0], embeddings[1]))  # Dog vs Puppy
print(cos(embeddings[0], embeddings[2]))  # Dog vs Cat
print(cos(embeddings[0], embeddings[4]))  # Dog vs Kitten


#Positional Embedding : Transformer model takes a set of toekns.
