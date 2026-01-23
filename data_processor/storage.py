from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from typing import List
import os

embedding_model_name = os.getenv('MYKNOW_EMBEDDING_MODEL', 'nomic-embed-text')
persist_directory = os.getenv('MYKNOW_PERSIST_DIR', 'myknowledge-vectordb')

def get_embedding_store() -> Chroma:
    embedding_model = OllamaEmbeddings(model=embedding_model_name)
    embedding_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )
    return embedding_store

embedding_store = get_embedding_store()
print("Embedding store initialized.")

def add_embeddings(docs: List[Document]) -> None:
    embedding_store.add_documents(
        documents=docs,
    )
