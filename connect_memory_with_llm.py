import os
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS

# 🔑 Insert your Hugging Face API key directly here
HUGGINGFACEHUB_API_TOKEN = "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"  

# Set environment variable (so all libraries can see it)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN

DB_FAISS_PATH = "vectorstore/db_faiss"

# Embeddings
embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
)

# Load FAISS
db = FAISS.load_local(
    folder_path=DB_FAISS_PATH,
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)
print("FAISS database loaded successfully.")

# Load LLM
def load_llm(repo_id):
    return HuggingFaceEndpoint(
        repo_id=repo_id,
        huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
        temperature=0.4
    )

# Conversation Chain
def get_conversation_chain(vectorstore):
    llm = load_llm(repo_id="google/flan-t5-xxl")  # ✅ make sure you accepted this model on HF
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=vectorstore.as_retriever(), memory=memory
    )

# Chatbot Loop
def main():
    qa_chain = get_conversation_chain(db)
    print("Welcome to the Medical Chatbot. Type 'exit' to quit.")
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            print("Goodbye!")
            break
        try:
            response = qa_chain.invoke({"question": query})
            print(f"Bot: {response['answer']}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
