from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embedding_model_name = 'nomic-embed-text'
persist_directory = 'vectordb'
chat_model = 'gemini-3-flash-preview'
api_key = ''

def get_embedding_store() -> Chroma:
    embedding_model = OllamaEmbeddings(model=embedding_model_name)
    embedding_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )
    return embedding_store

store = get_embedding_store()
retriever = store.as_retriever()
llm = ChatGoogleGenerativeAI(
    model=chat_model,
    temperature=0.1,
    streaming=True,
    api_key=api_key,
)

messages = [
    SystemMessage(
        content="You are a helpful assistant that provides information based on the provided context."
    ),
]

def chat() -> None:
    global messages

    while True:
        user_input = input("Me: ")

        relevant_docs = retriever.invoke(user_input)
        docs_context = "\n\n".join([doc.page_content for doc in relevant_docs])
        context = docs_context if docs_context else "No relevant context found."

        messages.append(
            HumanMessage(
                content=(
                    f"Context:\n{context}\n\n"
                    f"Question: {user_input}\n"
                    "Answer based on the context if context found."
                )
            )
        )

        print("Chatbot:")

        response_stream = llm.stream(messages)

        full_response = ""
        for chunk in response_stream:
            if chunk.text:
                print(chunk.text, end='', flush=True)
                full_response += chunk.text

        messages.append(AIMessage(content=full_response))
        print()

chat()