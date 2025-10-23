#We’ll implement two patterns:
  #1. Content-based: find top-K nearest items to an item id.
#2. Query-based: find top-K items similar to a query string.

from src.vectorstore import query_top_k
from src.embedding import embed_texts
from src.config import PINECONE_INDEX
import pinecone

def recommend_by_text(query_text,top_k=5):
    vec=embed_texts(query_text)
    matches=query_top_k(PINECONE_INDEX,vec,top_k=top_k)
    #normalise or return useful info
    results=[]
    for m in matches:
        results.append({"id":m["id"], "score":m["score"],"metadata":m.get("metadata")})
    return results

def recommend_for_item(item_id,top_k=5):
    index=pinecone.Index(PINECONE_INDEX)
    #fectch vector for item_id
    resp=index.fetch(ids=[str(item_id)])
    vectors=resp.get("vectors", {})
    if str(item_id) not in vectors:
        raise ValueError("Item not found in Index")
    query_vector=vectors[str(item_id)]["values"]
    matches=query_top_k(PINECONE_INDEX,query_vector,top_k=top_k+1)
    #remove the item itself from results
    filtered=[m for m in matches if m['id']!=str(item_id)]
    results=[{"id":m["id"],"score":m["score"],"metadata":m.get("metadata")} for m in filtered[:top_k]]
    return results
if __name__=="__main__":
    q="give me crux about the latest in ai"
    recommendations=recommend_by_text(q,top_k=3)
    print("\n **Recommendations for your query:**\n")

    for r in recommendations:
        md=r["metadata"]
        print(f"ID:{r['id']}")
        print(f"Score:{r['score']:.4f}")
        print(f"Title:{md.get('title')}")
        print(f"Category:{md.get('category')}")
        print(f"Description:{md.get('description')[:200]}...")
        print("-"*80)