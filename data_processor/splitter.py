from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from typing import List, Dict
import os

chunk_size = int(os.getenv('MYKNOW_CHUNK_SIZE', 2000))
chunk_overlap = int(os.getenv('MYKNOW_CHUNK_OVERLAP', 200))

enrich_model_name = os.getenv('MYKNOW_ENRICH_MODEL', 'deepseek-r1:8b')

enrich_model = ChatOllama(model=enrich_model_name, reasoning=False, disable_streaming=True)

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
