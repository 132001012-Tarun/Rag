
# from dotenv import load_dotenv
# from pathlib import Path
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter 
# from langchain_openai import OpenAIEmbeddings
# from langchain_qdrant import QdrantVectorStore, RetrievalMode
# from qdrant_client import QdrantClient
# from qdrant_client.http.models import Distance, VectorParams

# load_dotenv()

# pdf_path = Path(__file__).parent / "nodejs.pdf"

# # Load the PDF document
# loader = PyPDFLoader(str(pdf_path))
# docs = loader.load() # This will give you a list of Document objects, each containing the text and metadata of a page in the PDF.

# # Split the document into smaller chunks
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=400)
# chunks = text_splitter.split_documents(docs)

# #vector Embeddings
# embedding_model= OpenAIEmbeddings(
#     model="text-embedding-3-large",
# )


# # Create a Qdrant client for local storage
# client = QdrantClient(url="http://localhost:6333")

# # Create a collection with dense vectors
# client.create_collection(
#     collection_name="my_documents",
#     vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
# )

# qdrant = QdrantVectorStore(
#     client=client,
#     collection_name="my_documents",
#     embedding=embedding_model,
# )
from dotenv import load_dotenv

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

pdf_path = Path(__file__).parent / "dsa.pdf"

# Load this file in python program
loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

# Split the docs into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400
)

chunks = text_splitter.split_documents(documents=docs)

# Vector Embeddings
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

#vector store
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url="http://localhost:6333",
    collection_name="learning_rag"
)

print("Indexing of documents done....")