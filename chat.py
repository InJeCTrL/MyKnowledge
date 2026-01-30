from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
import os

chat_model = os.getenv('MYKNOW_CHAT_MODEL', 'gemini-3-flash-preview')
chat_api_key = os.getenv('MYKNOW_CHAT_API_KEY', '')
if not chat_api_key:
    raise ValueError("Environment variable MYKNOW_CHAT_API_KEY is not set.")

from data_processor.storage import embedding_store

retriever = embedding_store.as_retriever()
llm = ChatGoogleGenerativeAI(
    model=chat_model,
    temperature=0.1,
    streaming=True,
    api_key=chat_api_key,
)

messages = [
    SystemMessage(
        content="You are a helpful assistant that chat with user based on chat history and context (if there is context)."
    ),
]

def chat() -> None:
    global messages

    while True:
        user_input = input("Me: ")

        relevant_docs = retriever.invoke(user_input)
        docs_context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        print(f"[Retrieved {len(relevant_docs)} chunks]")
        
        if docs_context:
            content=(
                f"Context:\n{docs_context}\n\n"
                f"Question: {user_input}\n"
                "Answer based on the context."
            )
        else:
            content=(
                f"Question: {user_input}\n"
                "Answer based on chat history."
            )

        messages.append(
            HumanMessage(
                content=content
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