from sentence_transformers import SentenceTransformer
import numpy as np
from src.config import SBERT_MODEL

#instiate once globally
_model=None

def get_model():
    global _model
    if _model is None:
        _model=SentenceTransformer(SBERT_MODEL)
    return _model
def embed_texts(texts):
    """
    texts:list[str] or str
    returns: np.ndarray of shape (n,dim)
    """
    model=get_model()
    if isinstance(texts,str):
        texts=[texts]
    embeddings=model.encode(texts,convert_to_numpy=True, show_progress_bar=False)
    return embeddings
def embed_query(text):
    return embed_texts([text])[0]
