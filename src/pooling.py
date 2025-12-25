''''




Sentence embedding methods (least to most popular):
* Static Word Vector Aggregation (Word2Vec / GloVe) - Involves taking pre-trained word vectors (like GloVe or FastText) and performing a simple operation like Mean or Max Pooling
* Classical Weighted Averaging (TF-IDF / BM25) - A non-neural approach that calculates a vector based on term frequency and importance
* LLM-derived Embeddings - A surging 2025 trend where full Large Language Models (like Qwen, Llama, or Mistral) are used as backbones for embeddings. Examples: Qwen3-Embedding-8B, llama-embed-nemotron-8b
* Universal Sentence Encoder (USE) - Developed by Google, this model uses a transformer-based encoder or a Deep Averaging Network (DAN). 
* Sentence-Transformers (SBERT) - A specific framework that fine-tunes Siamese BERT networks for semantic search. Key Examples: all-MiniLM-L6-v2, multi-qa-mpnet-base-dot-v1
* Transformer-based Models (Bi-Encoders) - These models use a transformer backbone (like BERT, RoBERTa, or specialized LLMs) to generate high-dimensional vectors.  Pooling Strategy: Typically use Mean Pooling (averaging all token embeddings) or the [CLS] token representation.  Examples: OpenAI's text-embedding-3, BAAI's BGE-M3, and Microsoft's E5 series.


'''




import torch
from transformers import AutoTokenizer, AutoModelForCausalLM



def apply_heuristic_attention_pooling(token_embeddings, attention_mask):
    """
    Applies a simple, non-trainable heuristic attention pooling to token embeddings.

    This method assigns higher "attention" to non-padding tokens, and can 
    be modified to focus on certain positions (e.g., the start or end of the 
    sequence) based on simple rules, rather than learned weights. 
    Here we use a simplified approach focusing on the sequence end (EOS) token 
    which is a common practice for some causal LLMs.
    
    Args:
        token_embeddings (torch.Tensor): Tensor of shape (batch_size, seq_len, emb_dim)
        attention_mask (torch.Tensor): Tensor of shape (batch_size, seq_len)
    
    Returns:
        torch.Tensor: Pooled sentence embedding of shape (batch_size, emb_dim)
    """
    # Ensure inputs are on the same device
    token_embeddings = token_embeddings.to(attention_mask.device)

    # In this specific model (Causal LM), the last token often carries the most 
    # information for the final prediction, so we can extract that. This is 
    # an example of a simple, non-trainable pooling strategy.

    # Find the position of the last actual token (before padding)
    # The mask sums will give the actual sequence lengths for each item in the batch
    sequence_lengths = attention_mask.sum(dim=1) - 1 # Adjust for 0-based indexing

    # Use advanced indexing to select the last token embedding for each batch item
    # This creates a tensor of shape (batch_size, emb_dim)
    pooled_embeddings = token_embeddings[torch.arange(token_embeddings.shape[0]), sequence_lengths]

    return pooled_embeddings


def attention_pooling(text_list, verbose=False):
    """
    Docstring for attention_pooling
    
    :param text_list: list of text (usually sentences) ie. ["Attention pooling is useful.", "This example shows a non-trainable method."]
    :param verbose: print results as they are available
    """
    # 1. Load the model and tokenizer
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Load as a CausalLM model to get access to the hidden states/embeddings
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval() # Set model to evaluation mode
    
    # 2. Prepare sample text
    #text = ["Attention pooling is useful.", "This example shows a non-trainable method."]
    embeddings = []
    for text in text_list:
        # Tokenize the input text
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # 3. Get token embeddings
        with torch.no_grad():
            # We run a forward pass to get all hidden states, specifically the last one
            outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # The last hidden state contains token-level embeddings: (batch_size, seq_len, emb_dim)
            token_embeddings = outputs.hidden_states[-1]

        # 4. Apply the heuristic attention pooling
        sentence_embedding = apply_heuristic_attention_pooling(token_embeddings, attention_mask)

        # 5. Print the results
        if verbose:
            print(f"Token embeddings shape: {token_embeddings.shape}")
            print(f"Pooled sentence embeddings shape: {sentence_embedding.shape}")
            print("\nPooled Embeddings (first sentence):")
            print(sentence_embedding[0][:10])
        embeddings.append(sentence_embedding)

    return embeddings









from langchain_huggingface import HuggingFaceEmbeddings

def static_word_aggregation(text_list, type='max'):
    """
    Calculates a sentence embedding using max pooling on a list of item embeddings.
    Args:
        embeddings_list (list): A list of word/token embeddings (e.g., [np.array, np.array, ...])
    Returns:
        np.ndarray: A single vector representing the max-pooled sentence embedding.
    """
    method_map = {
        'max': torch.max,
        'mean': torch.mean,
    }
    embeddings_model = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")
    embeddings = []
    for text in text_list:
        embeddings_matrix = embeddings_model.embed_documents([text])
        # Perform max pooling across the sequence dimension (axis 0)
        # This takes the maximum value for each feature dimension.
        #text_embedding, indices = method_map[type](torch.FloatTensor(embeddings_matrix), axis=0)
        text_embedding = torch.FloatTensor(embeddings_matrix)
        embeddings.append(text_embedding)
    return embeddings