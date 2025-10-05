# 🔍 RAG Document Search System

A powerful document search application built with **Streamlit** and **LlamaIndex** that allows users to upload multiple documents and ask natural language questions to retrieve relevant information.

## ✨ Features

- 📄 **Multi-document Upload**: Support for PDF, TXT, DOCX, and Markdown files
- 🧠 **Smart Search**: AI-powered semantic search using BGE-M3 embeddings
- 💾 **In-Memory Processing**: No file storage, fully cloud-deployment ready
- 🔄 **Session Isolation**: Fresh database for each user session
- ⚡ **Real-time Results**: Instant search with relevance scoring
- 🎨 **Modern UI**: Clean, responsive interface with dark/light themes

## 🚀 Quick Start

### Local Development

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd rag-document-search
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run simple_streamlit.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:8501`

### Cloud Deployment

#### Streamlit Community Cloud (Recommended)
1. Push this repository to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Deploy with one click!

#### Other Platforms
- **Render**: Connect GitHub repo and deploy
- **Railway**: One-click deployment from GitHub
- **Heroku**: Git-based deployment

## 📖 How to Use

1. **Upload Documents**: Select one or multiple files (PDF, TXT, DOCX, MD)
2. **Process**: Click "Process All Documents" to create searchable chunks
3. **Search**: Ask natural language questions about your documents
4. **Explore Results**: View relevant passages with similarity scores

## 🛠️ Technical Stack

- **Frontend**: Streamlit
- **RAG Framework**: LlamaIndex
- **Vector Database**: ChromaDB (in-memory)
- **Embeddings**: BAAI/bge-m3 (multilingual)
- **Document Processing**: PyPDF2, python-docx, docx2txt

## 📁 Project Structure

```
├── simple_streamlit.py      # Main Streamlit application
├── llamaindex_pipeline.py   # RAG pipeline implementation
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
└── README.md              # Project documentation
```

## ⚙️ Configuration

The application uses in-memory processing by default. Key configurations in `config.py`:

- **Embedding Model**: BAAI/bge-m3
- **Chunk Size**: 512 tokens
- **Top-K Results**: 5
- **Similarity Threshold**: 0.7

## 🔒 Privacy & Security

- **No Data Persistence**: All data is processed in-memory
- **Session Isolation**: Each user gets a fresh database
- **Automatic Cleanup**: Data cleared when session ends
- **No File Storage**: Documents processed directly from upload buffer

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LlamaIndex](https://github.com/run-llama/llama_index) for the RAG framework
- [Streamlit](https://streamlit.io/) for the web framework
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [BAAI](https://huggingface.co/BAAI) for the embedding models

## 📞 Support

If you encounter any issues or have questions, please [open an issue](https://github.com/your-username/rag-document-search/issues) on GitHub.

---

Made with ❤️ using Streamlit | Powered by LlamaIndex RAG Pipeline