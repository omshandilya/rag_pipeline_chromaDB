"""
LlamaIndex IngestionPipeline implementation for document processing and RAG
"""
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.extractors import TitleExtractor, QuestionsAnsweredExtractor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.readers.file.base import SimpleDirectoryReader
import chromadb
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.vector_stores.types import VectorStoreQueryMode

from config import config

logger = logging.getLogger(__name__)

class LlamaIndexRAGPipeline:
    """RAG pipeline using LlamaIndex's IngestionPipeline"""
    
    def __init__(
        self,
        documents_path: str = None,
        embedding_model: str = None,
        chunk_size: int = None,
        log_level: str = "INFO"
    ):
        self.documents_path = documents_path or config.DOCUMENTS_PATH
        self.embedding_model = embedding_model or config.EMBEDDING_MODEL_NAME
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        
        self.set_log_level(log_level)
        self._setup_components()
        self._create_pipeline()
        
    def _setup_components(self):
        """Setup embedding model and vector store"""
        
        # Setup embedding model with timeout handling
        logger.info(f"Loading embedding model: {self.embedding_model}")
        try:
            self.embed_model = HuggingFaceEmbedding(
                model_name=self.embedding_model,
                trust_remote_code=True,
                device="cpu"  # Force CPU for Streamlit Cloud
            )
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise e
        
        # Setup vector store with ChromaDB (in-memory for deployment)
        logger.info("Setting up ChromaDB vector store (in-memory)")
        chroma_client = chromadb.EphemeralClient()  # In-memory client
        chroma_collection = chroma_client.get_or_create_collection(config.CHROMA_COLLECTION_NAME)
        self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        logger.info(f"Vector store connected - Collection: {config.CHROMA_COLLECTION_NAME}")
        
        # Configure global settings
        Settings.embed_model = self.embed_model
        
    def _create_pipeline(self):
        """Create the ingestion pipeline"""
        self.pipeline = IngestionPipeline(
            transformations=[
                SemanticSplitterNodeParser(
                    buffer_size=1,
                    breakpoint_percentile_threshold=65,
                    embed_model=self.embed_model
                ),
                self.embed_model
            ],
            vector_store=self.vector_store
        )
        
    def load_documents(self, documents_path: str = None) -> List[Document]:
        """Load documents from directory"""
        path = documents_path or self.documents_path
        logger.info(f"Starting document loading from: {path}")
        logger.debug(f"Supported extensions: {config.SUPPORTED_EXTENSIONS}")
        
        reader = SimpleDirectoryReader(
            input_dir=path,
            required_exts=config.SUPPORTED_EXTENSIONS,
            recursive=False
        )
        
        documents = reader.load_data()
        logger.info(f"Document names: {[doc.metadata.get('file_name', 'Unknown') for doc in documents]}")        
        if documents:
            logger.info(f"Successfully loaded {len(documents)} documents")
            for i, doc in enumerate(documents[:5]):  # Log first 5 documents
                logger.debug(f"Document {i+1}: {doc.metadata.get('file_name', 'Unknown')} ({len(doc.text)} chars)")
            if len(documents) > 5:
                logger.debug(f"... and {len(documents) - 5} more documents")
        else:
            logger.warning(f"No documents found in {path} with extensions {config.SUPPORTED_EXTENSIONS}")
            
        return documents
        
    def ingest_documents(self, documents: List[Document] = None) -> Dict[str, Any]:
        """Ingest documents through the pipeline"""
        if documents is None:
            logger.info("No documents provided, loading from configured path...")
            documents = self.load_documents()
            
        logger.info(f"Starting ingestion of {len(documents)} documents...")
        
        try:
            logger.info("Running pipeline transformations (chunking, title extraction, embedding)...")
            nodes = self.pipeline.run(documents=documents)
            logger.info(f"Pipeline processing completed - Created {len(nodes)} nodes")
            
            # Log chunking statistics
            total_chars = sum(len(doc.text) for doc in documents)
            avg_node_size = sum(len(node.text) for node in nodes) / len(nodes) if nodes else 0
            logger.info(f"Chunking stats - Original: {total_chars} chars, Avg chunk: {avg_node_size:.0f} chars")
            
            # Create index from vector store
            logger.info("Creating vector index from processed nodes...")
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store,
                embed_model=self.embed_model
            )
            logger.info("Vector index created successfully")
            
            result = {
                "status": "success",
                "message": f"Successfully ingested {len(documents)} documents, created {len(nodes)} nodes",
                "documents_processed": len(documents),
                "nodes_created": len(nodes)
            }
            logger.info(f"Ingestion completed: {result['message']}")
            return result
            
        except Exception as e:
            logger.error(f"Error during ingestion: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Ingestion failed: {str(e)}"
            }
    
    def load_index(self) -> bool:
        """Load existing index from ChromaDB vector store"""
        try:
            logger.info("Loading existing index from ChromaDB...")
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store,
                embed_model=self.embed_model
            )
            logger.info("Index loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load index: {str(e)}")
            return False
    
    def search(
        self,
        query: str,
        top_k: int = None,
        similarity_threshold: float = None
    ) -> Dict[str, Any]:
        """Search documents using the index"""
        if not hasattr(self, 'index'):
            logger.info("No index found, attempting to load existing index...")
            if not self.load_index():
                logger.error("Search attempted but no index exists and failed to load")
                return {
                    "status": "error",
                    "message": "No index found and failed to load existing index. Please run ingestion first."
                }
            
            
        top_k = top_k or config.TOP_K_RESULTS
        similarity_threshold = similarity_threshold or config.SIMILARITY_THRESHOLD
        
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k,
            vector_store_query_mode=VectorStoreQueryMode.HYBRID
        )

        # Check if vector store has data (ChromaDB in-memory)
        logger.info("Checking ChromaDB for existing data...")

        logger.info(f"Searching for: '{query}' (top_k={top_k})")
        
        try:
            nodes = retriever.retrieve(query)
            logger.info(f"Search completed - Found {len(nodes)} relevant chunks")
            
            # If no results with HYBRID, try DEFAULT mode
            if not nodes:
                logger.info("No results with HYBRID mode, trying DEFAULT mode...")
                retriever = VectorIndexRetriever(
                    index=self.index,
                    similarity_top_k=top_k,
                    vector_store_query_mode=VectorStoreQueryMode.DEFAULT
                )
                nodes = retriever.retrieve(query)
                logger.info(f"DEFAULT mode search - Found {len(nodes)} relevant chunks")
            
            # Extract source nodes for detailed results
            results = []
            for i, node in enumerate(nodes):
                logger.debug(f"Result {i+1}: Score {node.score:.3f} - {node.node.metadata.get('file_name', 'Unknown')}")
                results.append({
                    "text": node.node.text,
                    "score": node.score,
                    "metadata": node.node.metadata
                })
            
            result = {
                "status": "success",
                "query": query,
                "results": results,
                "total_results": len(results)
            }
            
            if not results:
                result["message"] = "No relevant chunks found. Try different search terms or check if documents were properly ingested."
            logger.info(f"Search successful: {len(results)} results returned")
            return result
            
        except Exception as e:
            logger.error(f"Error during search: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Search failed: {str(e)}"
            }

    
    def run_full_pipeline(self, documents_path: str = None) -> Dict[str, Any]:
        """Run the complete pipeline from document loading to indexing"""
        logger.info("=== Starting Full RAG Pipeline ===")
        
        try:
            # Load documents
            logger.info("Step 1/2: Loading documents...")
            documents = self.load_documents(documents_path)
            
            if not documents:
                logger.warning("No documents loaded, pipeline cannot continue")
                return {
                    "status": "error",
                    "message": "No documents found to process"
                }
            
            # Ingest documents
            logger.info("Step 2/2: Processing and indexing documents...")
            result = self.ingest_documents(documents)
            
            if result["status"] == "success":
                logger.info("=== Full Pipeline Completed Successfully ===")
            else:
                logger.error("=== Full Pipeline Failed ===")
                
            return result
            
        except Exception as e:
            logger.error(f"Error in full pipeline: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Full pipeline failed: {str(e)}"
            }
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        stats = {
            "embedding_model": self.embedding_model,
            "vector_store": {
                "type": "ChromaDB",
                "collection": config.CHROMA_COLLECTION_NAME
            },
            "chunk_size": self.chunk_size,
            "supported_extensions": config.SUPPORTED_EXTENSIONS
        }
        
        if hasattr(self, 'index'):
            stats["index_created"] = True
        else:
            stats["index_created"] = False
            
        return stats
    
    def set_log_level(self, level: str):
        """Set logging level for this pipeline"""
        logger.setLevel(getattr(logging, level.upper()))
        
    @staticmethod
    def configure_logging(level: str = "INFO", format_str: str = None):
        """Configure logging for the entire module"""
        if format_str is None:
            format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        
        logging.basicConfig(
            level=getattr(logging, level.upper()),
            format=format_str,
            force=True
        )
