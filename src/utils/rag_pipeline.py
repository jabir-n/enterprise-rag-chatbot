import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Load environment variables from .env file
load_dotenv()

DB_DIR = "chroma_db"

def process_and_index_pdf(pdf_path: str):
    """Loads a PDF, splits it into chunks, and indexes it into ChromaDB."""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    # Split text into manageable pieces
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Embed and store chunks locally
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory=DB_DIR
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})

def query_rag(user_query: str, retriever):
    """Queries the knowledge base directly and generates an answer without complex chains."""
    # 1. Manually retrieve the relevant document chunks
    retrieved_docs = retriever.invoke(user_query)
    
    # 2. Combine the text contents of those chunks into one big context block
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # 3. UPDATED: More helpful prompt instructions
    prompt = f"""You are an advanced, helpful AI assistant. Your task is to analyze the retrieved context and answer the user's question accurately. 

If the user asks for a summary, an overview, or what the document is about, use the context to explain what the file contains. Only state that you don't know if the context is completely irrelevant to the question.

Context:
{context}

Question: {user_query}
Answer:"""

    # 4. Generate the answer directly using the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    response = llm.invoke(prompt)
    
    return {
        "answer": response.content,
        "context": retrieved_docs
    }