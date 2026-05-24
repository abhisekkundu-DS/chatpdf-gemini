import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
import warnings
import traceback

# Suppress the google.generativeai deprecation warning
warnings.filterwarnings('ignore', category=FutureWarning)

import google.generativeai as genai

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# =========================
# LOAD API KEY
# =========================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found in .env file. Please add it.")
    st.stop()

try:
    genai.configure(api_key=GOOGLE_API_KEY)
except Exception as e:
    st.error(f"❌ Failed to configure Google API: {str(e)}")
    st.stop()


# =========================
# READ PDF TEXT
# =========================

def get_pdf_text(pdf_docs):
    """Extract text from PDF documents with error handling"""
    text = ""
    total_pages = 0
    
    try:
        for pdf_idx, pdf in enumerate(pdf_docs):
            try:
                pdf_reader = PdfReader(pdf)
                pages = len(pdf_reader.pages)
                total_pages += pages
                
                st.write(f"📄 Processing: {pdf.name} ({pages} pages)")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text += page_text + "\n"
                    except Exception as e:
                        st.warning(f"⚠️ Could not extract text from page {page_num + 1} in {pdf.name}")
                        
            except Exception as e:
                st.error(f"❌ Error reading {pdf.name}: {str(e)}")
                continue
        
        if not text.strip():
            st.error("❌ No text could be extracted from any PDF file!")
            return None
            
        st.success(f"✅ Extracted text from {total_pages} pages")
        return text
        
    except Exception as e:
        st.error(f"❌ Unexpected error: {str(e)}")
        traceback.print_exc()
        return None


# =========================
# SPLIT TEXT INTO CHUNKS
# =========================

def get_text_chunks(text):
    """Split text into chunks for processing"""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=10000,
            chunk_overlap=1000
        )
        chunks = text_splitter.split_text(text)
        st.write(f"📊 Created {len(chunks)} text chunks")
        return chunks
    except Exception as e:
        st.error(f"❌ Error splitting text: {str(e)}")
        return None


# =========================
# CREATE VECTOR STORE
# =========================

def get_vector_store(text_chunks):
    """Create and save FAISS vector store"""
    try:
        st.write("🔄 Creating embeddings...")
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            task_type="retrieval_document"
        )
        
        st.write("🔄 Building FAISS index...")
        vector_store = FAISS.from_texts(
            text_chunks,
            embedding=embeddings
        )
        
        st.write("💾 Saving vector store...")
        vector_store.save_local("faiss_index")
        st.success("✅ Vector store created successfully!")
        
    except Exception as e:
        st.error(f"❌ Error creating vector store: {str(e)}")
        traceback.print_exc()


# =========================
# FORMAT DOCUMENTS
# =========================

def format_docs(docs):
    """Combine documents into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)


# =========================
# USER QUESTION
# =========================

def user_input(user_question):
    """Process user question and get response"""
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            task_type="retrieval_query"
        )

        # Check if faiss_index exists
        if not os.path.exists("faiss_index"):
            st.error("❌ Please upload and process PDF files first!")
            return

        # Load the vector database
        new_db = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )

        # Find relevant documents
        docs = new_db.similarity_search(user_question)

        # Create the prompt template
        prompt_template = """
Answer the question as detailed as possible from the provided context.

If the answer is not available in the provided context, just say:
"answer is not available in the context"

Do not provide a wrong answer.

Context:
{context}

Question:
{question}

Answer:
"""

        prompt = ChatPromptTemplate.from_template(prompt_template)

        # Create the model
        model = ChatGoogleGenerativeAI(
            model="gemini-1.5-pro",
            temperature=0.3
        )

        # Create the chain using LCEL (LangChain Expression Language)
        chain = (
            {
                "context": lambda x: format_docs(docs),
                "question": RunnablePassthrough()
            }
            | prompt
            | model
            | StrOutputParser()
        )

        # Get response
        response = chain.invoke(user_question)

        st.write("### 📝 Reply:")
        st.write(response)
        
    except Exception as e:
        st.error(f"❌ Error processing question: {str(e)}")
        traceback.print_exc()


# =========================
# MAIN FUNCTION
# =========================

def main():

    st.set_page_config(page_title="Chat PDF")

    st.header("🤖 Chat with PDF using Gemini")

    user_question = st.text_input(
        "❓ Ask a Question from the PDF Files"
    )

    if user_question:
        user_input(user_question)

    with st.sidebar:

        st.title("📋 Menu")

        pdf_docs = st.file_uploader(
            "📤 Upload your PDF Files",
            accept_multiple_files=True,
            type=['pdf']
        )

        if st.button("✅ Submit & Process"):
            
            if not pdf_docs:
                st.error("❌ Please upload at least one PDF file!")
                return

            with st.spinner("⏳ Processing PDFs..."):

                raw_text = get_pdf_text(pdf_docs)
                
                if raw_text is None:
                    return

                text_chunks = get_text_chunks(raw_text)
                
                if text_chunks is None:
                    return

                get_vector_store(text_chunks)


# =========================
# RUN APP
# =========================

if __name__ == "__main__":
    main()