from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
import splitter as splitter
import loader as loader
from langchain_chroma import Chroma
from typing import List
import os

embedding_model_name = 'nomic-embed-text'
persist_directory = 'vectordb'

def get_embedding_store() -> Chroma:
    embedding_model = OllamaEmbeddings(model=embedding_model_name)
    embedding_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )
    return embedding_store

def add_embeddings(embedding_store: Chroma, docs: List[Document]) -> None:
    embedding_store.add_documents(
        documents=docs,
    )

if __name__ == "__main__":
    store = get_embedding_store()
    print("Embedding store initialized.")

    folder_path = './data/raw'

    filelist = loader.get_filelist(folder_path)
    new_files, removed_files = loader.get_mismatch_files(filelist, folder_path)

    print(f"Removed files: {len(removed_files)}\n")

    for idx_file, filepath in enumerate(removed_files):
        print(f"Removing embeddings for deleted file ({idx_file+1} / {len(removed_files)}): {filepath}")

        store.delete(filter={'source': filepath})
        print("- Removed embeddings from store.")

        loader.conn.execute('DELETE FROM data WHERE filepath = ?', (filepath,))
        loader.conn.commit()
        print("- Removed embeddings and metadata.")

    print(f"New or modified files: {len(new_files)}\n")

    for idx_file, filepath in enumerate(new_files):
        print(f"Processing new/modified file ({idx_file+1} / {len(new_files)}): {filepath}")

        uniform_content = loader.uniform_file(filepath, folder_path)
        print("- File content uniformed.")

        metadata = {'source': filepath}
        docs = splitter.split_text(uniform_content, metadata)
        print(f"- File splitted into {len(docs)} documents.")
        
        if not docs:
            print("- No documents to process, skipping to next file.")
            continue

        for idx_doc, doc in enumerate(docs):
            doc.page_content = splitter.enrich_text(doc.page_content)
            print(f"\r-- Enriched document {idx_doc+1} / {len(docs)}", end='')
        print("\n- File contents enriched.")

        add_embeddings(store, docs)
        print(f"- Added {len(docs)} documents to the embedding store.")

        loader.conn.execute('REPLACE INTO data (filepath, hash) VALUES (?, ?)', 
                            (filepath, loader.calculate_file_hash(os.path.join(folder_path, filepath))))
        loader.conn.commit()
        print("- Updated metadata.")

    print("\nEmbedding completed.")
