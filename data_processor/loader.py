from storage import embedding_store
from typing import List, Tuple, Set
from markitdown import MarkItDown
import hashlib
import os

markdownifier = MarkItDown()

def calculate_file_hash(fullpath: str) -> str:
    with open(fullpath, 'rb') as f:
        file_data = f.read()
    sha1 = hashlib.sha1()
    sha1.update(file_data)
    return sha1.hexdigest()

def get_mismatch_files(relative_path_list: List[str], folder_path: str) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    all_chunks = embedding_store.get()

    all_paths = set()
    path_hash_map = {}
    for metadata in all_chunks['metadatas']:
        metadata_path = metadata.get('path', '')
        metadata_hash = metadata.get('hash', '')
        metadata_all_done = metadata.get('all_done', False)
        all_paths.add(metadata_path)
        if not metadata_all_done:
            continue
        path_hash_map[metadata_path] = metadata_hash

    raw_path_set = set(relative_path_list)
    recorded_set = set(path_hash_map.keys())
    removed_files = recorded_set - raw_path_set
    incomplete_files = all_paths - recorded_set
    new_files = raw_path_set - recorded_set
    changed_files = set()

    for filepath in recorded_set & raw_path_set:
        filehash = calculate_file_hash(os.path.join(folder_path, filepath))
        if path_hash_map[filepath] != filehash:
            changed_files.add(filepath)

    return (new_files, removed_files, incomplete_files, changed_files)

def get_filelist(folder_path: str) -> List[str]:
    files = []
    for root, _, filenames in os.walk(folder_path):
        for name in filenames:
            full_path = os.path.join(root, name)
            relative_path = os.path.relpath(full_path, folder_path)
            files.append(relative_path)
    return files

def uniform_file(file_path: str, folder_path: str) -> str:
    full_path = os.path.join(folder_path, file_path)
    uniform_content = markdownifier.convert(full_path)

    return uniform_content.markdown
