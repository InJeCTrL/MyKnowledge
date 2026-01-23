from storage import embedding_store, add_embeddings
import splitter as splitter
import loader as loader
import os

if __name__ == "__main__":
    folder_path = os.getenv('MYKNOW_FOLDER_PATH', '')
    if not folder_path:
        raise ValueError("Environment variable MYKNOW_FOLDER_PATH is not set.")
    if not os.path.isdir(folder_path):
        raise ValueError(f"Folder path '{folder_path}' does not exist or is not a directory.")

    filelist = loader.get_filelist(folder_path)
    new_files, removed_files, incomplete_files, changed_files = loader.get_mismatch_files(filelist, folder_path)

    print(f"Removed files: {len(removed_files)}\n")

    for idx_file, filepath in enumerate(removed_files):
        print(f"Removing embeddings for removed file ({idx_file+1} / {len(removed_files)}): {filepath}")

        embedding_store.delete(where={'path': filepath})
        print("- Removed embeddings from store.")

    for idx_file, filepath in enumerate(incomplete_files):
        print(f"Removing embeddings for incomplete-embedded file ({idx_file+1} / {len(incomplete_files)}): {filepath}")

        embedding_store.delete(where={'path': filepath})
        print("- Removed embeddings from store.")

    for idx_file, filepath in enumerate(changed_files):
        print(f"Removing embeddings for changed file ({idx_file+1} / {len(incomplete_files)}): {filepath}")

        embedding_store.delete(where={'path': filepath})
        print("- Removed embeddings from store.")

    new_changed_files = (new_files | changed_files)

    print(f"New or changed files: {len(new_changed_files)}\n")

    for idx_file, filepath in enumerate(new_changed_files):
        print(f"Processing new/modified file ({idx_file+1} / {len(new_files)}): {filepath}")

        uniform_content = loader.uniform_file(filepath, folder_path)
        print("- File content uniformed.")

        metadata = {
            'path': filepath,
            'hash': loader.calculate_file_hash(os.path.join(folder_path, filepath)),
            'all_done': False
        }
        docs = splitter.split_text(uniform_content, metadata)
        print(f"- File splitted into {len(docs)} documents.")
        
        if not docs:
            print("- No documents to process, skipping to next file.")
            continue

        for idx_doc, doc in enumerate(docs):
            doc.page_content = splitter.enrich_text(doc.page_content)
            print(f"\r-- Enriched document {idx_doc+1} / {len(docs)}", end='')
            try:
                add_embeddings([doc])
                print(" , added document to the embedding store.", end='')
            except:
                print(f"\r-- Skipping adding {idx_doc+1} / {len(docs)}, exception while adding document to embedding store.")
        print()

        added_chunks = embedding_store.get(
            where={'path': filepath}
        )
        ids = added_chunks.get('ids', [])
        if not ids:
            print("- No embeddings added, skipping metadata update.")
            continue

        tag_doc_id = ids[0]
        tag_doc_text = added_chunks['documents'][0]
        tag_doc_metadata = added_chunks['metadatas'][0]
        tag_doc_metadata['all_done'] = True
        embedding_store.update_document(
            document_id=ids[0],
            document=splitter.create_document(page_content=tag_doc_text, metadata=tag_doc_metadata),
        )
        print("- Updated metadata.")

    print("\nEmbedding completed.")
