from markitdown import MarkItDown
from typing import List, Tuple
import sqlite3
import hashlib
import os

conn = sqlite3.connect('knowledge-metadata.db')
conn.execute('CREATE TABLE IF NOT EXISTS data (id INTEGER PRIMARY KEY, filepath TEXT unique, hash TEXT)')
conn.commit()

markdownifier = MarkItDown()

def calculate_file_hash(file_path: str) -> str:
    with open(file_path, 'rb') as f:
        file_data = f.read()
    sha1 = hashlib.sha1()
    sha1.update(file_data)
    return sha1.hexdigest()

def get_mismatch_files(file_list: List[str], folder_path: str) -> Tuple[List[str], List[str]]:
    cursor = conn.execute('SELECT filepath, hash FROM data')
    recorded_files = {row[0]:row[1] for row in cursor.fetchall()}
    cursor.close()

    file_set = set(file_list)
    recorded_set = set(recorded_files.keys())

    mismatch_files = file_set - recorded_set

    for filepath in file_list:
        filehash = calculate_file_hash(os.path.join(folder_path, filepath))
        if recorded_files.get(filepath) != filehash:
            mismatch_files.add(filepath)

    return (list(mismatch_files), recorded_set - file_set)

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
