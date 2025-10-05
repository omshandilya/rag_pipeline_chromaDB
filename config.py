"""Configuration settings"""
import os

class Config:
    DOCUMENTS_PATH = "./uploads"
    SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx", ".md",".pptx",".ppt",".doc",".csv"]
    # ChromaDB settings
    CHROMA_COLLECTION_NAME = "rag_documents"
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384
    TOP_K_RESULTS = 5
    SIMILARITY_THRESHOLD = 0.7
    CHUNK_SIZE = 512

config = Config()
