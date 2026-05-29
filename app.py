import streamlit as st
import os
from src.utils.rag_pipeline import process_and_index_pdf, query_rag

st.set_page_config(page_title="Enterprise RAG Chatbot", layout="centered", page_icon="🤖")

st.title("🤖 Chat with Your Knowledge Base")
st.markdown("Upload a document below to give the AI context, then start chatting!")

# --- Session State Initializations ---
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = [{"role": "assistant", "content": "Hello! Upload a PDF, and I'll answer anything about it."}]

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# --- Sidebar File Upload ---
with st.sidebar:
    st.header("📁 Document Ingestion")
    uploaded_file = st.file_uploader("Upload your target PDF", type=["pdf"])
    
    if uploaded_file:
        if "current_file" not in st.session_state or st.session_state.current_file != uploaded_file.name:
            with st.spinner("Analyzing and parsing document vector layers..."):
                # Ensure the data directory exists
                os.makedirs("data", exist_ok=True)
                temp_path = os.path.join("data", uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Build RAG components
                st.session_state.retriever = process_and_index_pdf(temp_path)
                st.session_state.current_file = uploaded_file.name
                st.success(f"Successfully indexed: {uploaded_file.name}")

# --- Render Chat History UI ---
for message in st.session_state.ui_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input Processing ---
if user_query := st.chat_input("Ask something about the document...", disabled=(st.session_state.retriever is None)):
    
    # 1. Display User Message immediately
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.ui_messages.append({"role": "user", "content": user_query})
    
    # 2. Compute AI Response
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer..."):
            
            # Call our explicit backend function directly
            response = query_rag(user_query, st.session_state.retriever)
            
            answer = response["answer"]
            st.markdown(answer)
            
            # Display references used for this answer
            with st.expander("🔍 View Retrieved Sources"):
                for idx, doc in enumerate(response["context"]):
                    st.caption(f"**Source Chunk {idx+1} (Page {doc.metadata.get('page', 0) + 1}):**")
                    st.info(doc.page_content)
                    
    # 3. Save state update for the UI log
    st.session_state.ui_messages.append({"role": "assistant", "content": answer})

elif st.session_state.retriever is None:
    st.info("💡 Please upload a PDF document in the sidebar to activate the chat interface.")