from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

chunk_size = int(os.getenv('MYKNOW_CHUNK_SIZE', 2000))
chunk_overlap = int(os.getenv('MYKNOW_CHUNK_OVERLAP', 200))

enrich_model_name = os.getenv('MYKNOW_ENRICH_MODEL', 'deepseek-r1:8b')
enrich_api_key = os.getenv('MYKNOW_ENRICH_API_KEY', '')
enrich_api_base = os.getenv('MYKNOW_ENRICH_API_BASE', 'https://api.deepseek.com/v1')
enrich_max_workers = int(os.getenv('MYKNOW_ENRICH_MAX_WORKERS', 5))

enrich_model = ChatOpenAI(
    model=enrich_model_name,
    api_key=enrich_api_key,
    base_url=enrich_api_base,
)

splitter = MarkdownTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

def enrich_text(text: str) -> str:
    messages = [
        SystemMessage(
            content="Generate short semantic summaries for retrieval."
        ),
        HumanMessage(
            content=(
                "Summarize the core topic into 10 short key words. "
                "Generate in the Chinese Simplified, split by comma. "
                "Only provide the keywords without any additional explanation. "
                "Do NOT rewrite the original text.\n\n"
                f"{text}"
            )
        )
    ]
    response_content = str(enrich_model.invoke(messages).content)
    return f"{response_content}\n\nOriginal Text:\n\n{text}"

def enrich_texts_batch(texts: List[str]) -> List[str]:
    """批量并发处理多个文本的enrich操作"""
    results = [None] * len(texts)
    
    with ThreadPoolExecutor(max_workers=enrich_max_workers) as executor:
        future_to_index = {
            executor.submit(enrich_text, text): i 
            for i, text in enumerate(texts)
        }
        
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result()
            except Exception as e:
                print(f"Enrich failed for chunk {index}: {e}")
                results[index] = texts[index]  # 失败时保留原文
    
    return results

def split_text(text: str, metadata: Dict[str, str]) -> List[Document]:
    docs = splitter.create_documents(
        texts=[text],
        metadatas=[metadata],
    )
    return docs

def create_document(page_content: str, metadata: Dict[str, str]) -> Document:
    return Document(
        page_content=page_content,
        metadata=metadata
    )
