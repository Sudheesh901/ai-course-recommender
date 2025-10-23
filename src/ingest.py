import pandas as pd
from src.embedding import embed_texts
from src.vectorstore import upsert_vectors
from src.config import PINECONE_INDEX
import numpy as np
import os

def ingest_csv(path='data/articles.csv', id_col="id", text_col='description', batch_size=128):
    """
    Ingest CSV file into Pinecone vector store

    parameters:
    -path: str, path to csv file
    -id_col:str, name of the column containing unique ids
    -text_col:str, name of the column containing text that need to be embedded
    -batch_size:int, number of vectors to upsert in each batch
    """
    #check if file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found at path: {path}")
    print(f"Loading data from {path}...")
    df=pd.read_csv(path)
    print(f"Loaded {len(df)} records.")

    #validate columns
    required_cols={id_col,text_col}
    missing_cols=[col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in CSV: {missing_cols}")
    

    #extract texts for embedding
    texts=df[text_col].astype(str).tolist()

    #generate embeddings in batch
    embeddings=embed_texts(texts)
    dimension=embeddings.shape[1]
    print(f"Preparing to embed {len(texts)} texts...")

    #ensure pinecone index exists
    #create_index_if_not_exists(PINECONE_INDEX)

    print(f"Using existing Pinecone index: '{PINECONE_INDEX}'")

    #prepare ids and metadata
    
    metadata = df[['title', 'category',text_col]].rename(columns={text_col:'description'}).to_dict(orient='records')
    ids = df[id_col].astype(str).tolist()  # Ensure IDs are strings

    #upsert vectors in  batches
    upsert_vectors(PINECONE_INDEX, df[id_col].tolist(), embeddings, metadata, batch_size=batch_size)
    print(f"Ingested {len(df[id_col])} items into Pinecone index '{PINECONE_INDEX}'.")

if __name__=="__main__":
    ingest_csv(path="data/articles.csv")