import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI

load_dotenv()

# Page config
st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown(""" 
<style>
    .main {
        padding-top: 2rem;
    }
    .search-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .answer-container {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
    }
    .source-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #0ea5e9;
        margin-bottom: 1rem;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="header-title">📄 RAG PDF Assistant</div>', unsafe_allow_html=True)
st.markdown("Ask questions about your indexed PDF documents and get intelligent answers with source references.")

openai_client = OpenAI()

# Embedding model
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

# Connect to Qdrant
vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_rag",
    embedding=embedding_model,
)

# Search container
st.markdown('<div class="search-container">', unsafe_allow_html=True)
col1, col2 = st.columns([4, 1])
with col1:
    user_query = st.text_input("🔍 Ask something from the PDF", placeholder="e.g., What is Node.js?")
with col2:
    search_button = st.button("Search", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if search_button and user_query:
    with st.spinner("🔄 Searching and retrieving relevant information..."):
        # Retrieve relevant chunks
        search_results = vector_db.similarity_search(query=user_query)

        context = "\n\n".join([
            f"Page Content: {result.page_content}\n"
            f"Page Number: {result.metadata['page_label']}\n"
            f"File Location: {result.metadata['source']}"
            for result in search_results
        ])

        SYSTEM_PROMPT = f"""
You are a helpful AI assistant who answers user queries based on the available context retrieved from a PDF.

You should only answer based on the following context and guide the user to the correct page.

Context:
{context}
"""

        response = openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ]
        )

        answer = response.choices[0].message.content

    # Display answer
    st.markdown('<div class="answer-container">', unsafe_allow_html=True)
    st.markdown("### 🤖 AI Response")
    st.markdown(answer)
    st.markdown('</div>', unsafe_allow_html=True)

    # Display sources
    st.markdown("### 📚 Source References")
    for i, result in enumerate(search_results, 1):
        with st.container():
            st.markdown(f'<div class="source-card">', unsafe_allow_html=True)
            st.markdown(f"**Source {i}** - Page {result.metadata.get('page_label', 'N/A')}")
            st.markdown(f"📄 *{result.metadata.get('source', 'Unknown')}*")
            with st.expander(f"View Content (Source {i})"):
                st.markdown(result.page_content)
            st.markdown('</div>', unsafe_allow_html=True)