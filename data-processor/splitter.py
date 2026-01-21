from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from typing import List, Dict

chunk_size=800
chunk_overlap=120

enrich_model = 'deepseek-r1:8b'

model = ChatOllama(model=enrich_model, reasoning=False, disable_streaming=True)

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
                "Summarize the core topic and list key concepts in bullet points. "
                "Generate in the Chinese Simplified. Do NOT rewrite the original text.\n\n"
                f"{text}"
            )
        )
    ]
    response_content = str(model.invoke(messages).content)
    return f"{response_content}\n\nOriginal Text:\n{text}"

def split_text(text: str, metadata: Dict[str, str]) -> List[str]:
    docs = splitter.create_documents(
        texts=[text],
        metadatas=[metadata],
    )
    return docs
