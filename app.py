import os
import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS

# Hugging Face API Key
HUGGINGFACEHUB_API_TOKEN = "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"  
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN

DB_FAISS_PATH = "vectorstore/db_faiss"

# Load FAISS
embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
)

db = FAISS.load_local(
    folder_path=DB_FAISS_PATH,
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

# Load LLM
def load_llm(repo_id):
    return HuggingFaceEndpoint(
        repo_id=repo_id,
        huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
        temperature=0.4,
        max_new_tokens=512
    )

# Create conversation chain
def get_conversation_chain(vectorstore):
    llm = load_llm(repo_id="google/flan-t5-xxl")
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=vectorstore.as_retriever(), memory=memory
    )

# --- STREAMLIT UI ---
st.set_page_config(page_title="🩺 Medical Chatbot", page_icon="💊", layout="centered")

st.title("🩺 Medical Chatbot")
st.markdown("Ask any medical-related question based on your uploaded PDF knowledge base.")

# Session state for chat history
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = get_conversation_chain(db)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        st.chat_message("assistant").write(msg["content"])

# Chat input
if prompt := st.chat_input("Ask me anything about diagnosis & treatment..."):
    # Display user message
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Get response from chain
    try:
        response = st.session_state.qa_chain.invoke({"question": prompt})
        answer = response["answer"]
    except Exception as e:
        answer = f" Error: {e}"

    # Display assistant response
    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
