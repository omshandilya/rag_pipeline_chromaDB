import streamlit as st
import os
from datetime import datetime

# Page Config
st.set_page_config(page_title="RAG Search", page_icon="🔍", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
        .main {
            background-color: #F8FAFC;
        }
        .stButton>button {
            background-color: #2563EB;
            color: white;
            border-radius: 10px;
            padding: 0.6rem 1.2rem;
            border: none;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #1E40AF;
            transform: scale(1.05);
        }
        .result-card {
            background-color: white;
            padding: 1rem;
            border-radius: 10px;
            box-shadow: 0px 2px 8px rgba(0,0,0,0.1);
            margin-bottom: 1rem;
            color: black !important;
        }
        .title-text {
            color: #1E3A8A;
        }
        .upload-section {
            border: 2px dashed #60A5FA;
            padding: 2rem;
            border-radius: 12px;
            background-color: #EFF6FF;
        }
    </style>
""", unsafe_allow_html=True)

# Title Section
st.markdown("<h1 class='title-text'>🔍 RAG Document Search</h1>", unsafe_allow_html=True)
st.write("Welcome! Upload a document and ask natural language questions to search relevant answers from it.")

# Layout containers
upload_col, query_col = st.columns([1, 1.5])

with upload_col:
    st.markdown("### 📂 Upload Document")
    st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload your documents", 
        type=['pdf', 'txt', 'docx', 'md'], 
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) uploaded:")
        for file in uploaded_files:
            st.write(f"• {file.name}")
        process_button = st.button("⚙️ Process All Documents", use_container_width=True)
    else:
        process_button = None
        
    st.markdown("</div>", unsafe_allow_html=True)

with query_col:
    st.markdown("### 💬 Ask a Question")

# Import and initialize pipeline
try:
    from llamaindex_pipeline import LlamaIndexRAGPipeline
    st.sidebar.success("✅ LlamaIndex pipeline available")

    # Initialize fresh pipeline for each new session (in-memory)
    if 'pipeline' not in st.session_state:
        with st.spinner("🚀 Initializing fresh RAG pipeline..."):
            # Initialize new pipeline with in-memory database
            st.session_state.pipeline = LlamaIndexRAGPipeline()
            st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.sidebar.success(f"✅ Fresh session: {st.session_state.session_id}")
        st.sidebar.info("💾 All data stored in-memory")

    # Process the uploaded files
    if uploaded_files and process_button:
        with st.spinner("🧠 Processing document..."):
            try:
                # Process file in-memory without saving to disk
                from llama_index.core import Document
                import io
                
                documents = []
                
                # Process each uploaded file
                for uploaded_file in uploaded_files:
                    # Handle different file types in-memory
                    if uploaded_file.type == "text/plain":
                        # Text files
                        file_content = str(uploaded_file.read(), "utf-8")
                    elif uploaded_file.type == "application/pdf":
                        # PDF files - use PyPDF2 for in-memory processing
                        import PyPDF2
                        pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
                        file_content = ""
                        for page in pdf_reader.pages:
                            file_content += page.extract_text() + "\n"
                    elif uploaded_file.name.endswith('.docx'):
                        # DOCX files - use python-docx for in-memory processing
                        from docx import Document as DocxDocument
                        doc = DocxDocument(io.BytesIO(uploaded_file.read()))
                        file_content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                    else:
                        # Fallback for other formats
                        file_content = str(uploaded_file.read(), "utf-8", errors='ignore')
                    
                    # Create document object
                    document = Document(
                        text=file_content,
                        metadata={
                            "file_name": uploaded_file.name,
                            "file_type": uploaded_file.type,
                            "file_size": len(file_content)
                        }
                    )
                    documents.append(document)
                
                # Process all documents together
                result = st.session_state.pipeline.ingest_documents(documents)
                
            except Exception as e:
                result = {"status": "error", "message": f"File processing error: {str(e)}"}
        
        if result["status"] == "success":
            st.success(f"🎉 {len(uploaded_files)} document(s) processed successfully!")
            st.session_state.doc_ready = True
            st.session_state.processed_file_names = [f.name for f in uploaded_files]
            st.session_state.total_docs = len(uploaded_files)
        else:
            st.error(f"❌ Error: {result.get('message', 'Unknown error')}")

    # Query section
    if st.session_state.get('doc_ready', False):
        query = st.text_input("Enter your query", placeholder="e.g., What is the main idea discussed in this document?")
        if query:
            if st.button("🔎 Search", use_container_width=True):
                with st.spinner("🔍 Searching relevant passages..."):
                    result = st.session_state.pipeline.search(query)

                if result["status"] == "success":
                    st.markdown("### 📑 Results")
                    for i, res in enumerate(result["results"]):
                        with st.expander(f"Result {i+1} (Score: {res['score']:.3f})"):
                            st.markdown(f"**Source:** {res['metadata'].get('file_name', 'Unknown')}")
                            st.markdown(f"<div class='result-card'><p style='color: black;'>{res['text'][:1000]}{'...' if len(res['text']) > 1000 else ''}</p></div>", unsafe_allow_html=True)
                else:
                    st.warning("⚠️ No results found. Try rephrasing your query.")
        else:
            st.info("💡 Type a question to start searching.")
    else:
        st.info("📁 Please upload and process a document first.")

except Exception as e:
    st.error(f"⚠️ Error initializing pipeline: {e}")
    st.info("Make sure all dependencies are installed properly (e.g., `llamaindex_pipeline.py`).")

# Add session info in sidebar
with st.sidebar:
    st.markdown("### 🚀 Session Info")
    st.info("💾 Fully in-memory (no file/DB storage)")
    st.info("🆕 Fresh session for each user")
    st.info("⚡ Fast processing, no persistence")
    if st.session_state.get('session_id'):
        st.code(f"Session: {st.session_state.session_id}")
    if st.session_state.get('doc_ready', False):
        total_docs = st.session_state.get('total_docs', 1)
        if total_docs > 1:
            st.success(f"✅ Active: {total_docs} documents")
        else:
            st.success(f"✅ Active: {st.session_state.get('processed_file_names', ['Document'])[0]}")
    
    st.markdown("### 📁 Supported Formats")
    st.write("• PDF (.pdf)")
    st.write("• Text (.txt)")
    st.write("• Word (.docx)")
    st.write("• Markdown (.md)")
    
    # Manual clear button
    if st.button("🗑️ Clear & Restart", use_container_width=True):
        # Clear session state (this clears in-memory database too)
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>Made with ❤️ using Streamlit | Powered by LlamaIndex RAG Pipeline</p>",
    unsafe_allow_html=True,
)