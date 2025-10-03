What happens when LLM receives your query
Github Repo (for code): https://github.com/vv176/Week1_AI_Engineering


1. Context Engineering, Prompt Engineering, vs. Fine-tuning 


2. How ChatGPT Works 
A high-level flow of how text input is processed inside models like GPT-3/4: 
![alt text](img1.png)


3. Tokenization and Byte Pair Encoding (BPE) 
Tokenization splits text into smaller units (tokens) for the model to process.
Token IDs
Each token is assigned a unique integer ID.
These IDs are used to look up embeddings in the model’s vocabulary matrix.
Example: 



Positional Embeddings
Transformers are order-agnostic. Positional embeddings inject sequence order. 

Final embedding for each token: 
Final Embedding = Token Embedding + Positional Embedding 

Mergeable Tokens 
Tokenizers start from single characters or bytes.
Frequently co-occurring pairs are merged to form larger, efficient tokens.
Example:    p  +  izza   -->  pizza

