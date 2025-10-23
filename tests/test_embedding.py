from src.embedding import embed_texts
def test_embed_texts():
    v=embed_texts("test text")
    assert len(v)>0  #assuming embedding size is 1536