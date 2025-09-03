

# from langchain_community.document_loaders import PDFPlumberLoader, DirectoryLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS


# FILE_PATH = "data/diagnosis and treatment.pdf"

# def load_single_pdf(file_path):
    
#     loader = PDFPlumberLoader(file_path)
#     documents = loader.load()
#     return documents

# documents = load_single_pdf(FILE_PATH)
# #print("✅ Total PDF pages loaded:", len(documents))









# # step 2: Create Chunks



# def create_chunks(extracted_data):

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap= 50
#     )
#     text_chunks = text_splitter.split_documents(extracted_data)
#     return text_chunks

# text_chunks=create_chunks(extracted_data=documents)
# #print("Length of Text Chunks:", len(text_chunks))

# documents = [doc for doc in documents if doc.page_content.strip() != ""]
# #print("✅ Pages with actual text:", len(documents))






# # step 3: Create Vector Embeddings

# def get_embedding_model():

#     embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#     return embedding_model

#  embedding_model =  get_embedding_model()









# # step 4 : store embeddings in FAISS

# DB_FAISS_PATH = "vectorstore/db_faiss"

# db = FAISS.from_documents(text_chunks, embedding_model)

# db.save_local(DB_FAISS_PATH)


from langchain_community.document_loaders import PDFPlumberLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings   # ✅ FIXED import
from langchain_community.vectorstores import FAISS


FILE_PATH = "data/diagnosis and treatment.pdf"

# Step 1: Load PDF
def load_single_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    documents = loader.load()
    return documents

documents = load_single_pdf(FILE_PATH)
#print("✅ Total PDF pages loaded:", len(documents))




# Step 2: Create Chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

text_chunks = create_chunks(extracted_data=documents)
#print("✅ Total Text Chunks:", len(text_chunks))



# Remove empty pages (good practice)
documents = [doc for doc in documents if doc.page_content.strip() != ""]
#print("✅ Pages with actual text:", len(documents))





# Step 3: Create Vector Embeddings
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = get_embedding_model()






# Step 4: Store embeddings in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"

db = FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)

print("✅ FAISS Vectorstore created and saved at:", DB_FAISS_PATH)




