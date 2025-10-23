from pinecone import Pinecone
import os
from src.config import PINECONE_API_KEY, PINECONE_ENV, PINECONE_INDEX
from src.embedding import embed_texts
import math
from tqdm import tqdm

pc = Pinecone(api_key=PINECONE_API_KEY)

def upsert_vectors(index_name, ids, vectors, metadata=None, batch_size=100):
    """
    ids: list[str]
    vectors:numpy array or list of lists
    metadata: list[dict] or None
    """
    index=pc.Index(index_name)
    # Convert IDs to strings (Pinecone requires string IDs)
    ids = [str(id) for id in ids]
    for i in range(0, len(ids), batch_size):
        batch_ids=ids[i:i+batch_size]
        batch_vectors=vectors[i:i+batch_size].tolist()
        batch_metadata=metadata[i:i+batch_size] if metadata else None
        index.upsert(vectors=list(zip(batch_ids,batch_vectors,batch_metadata)))
    
def query_top_k(index_name, query_vector, top_k=10, include_metadata=True):
    """
    Query top_k most similar items from Pinecone index.
    """
    
    index = pc.Index(index_name)
    
    response = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=include_metadata
    )
    
    # response['matches'] is a list of dicts: {id, score, metadata}
    return response['matches']