# 🚀 Advanced RAG System

An intelligent Retrieval-Augmented Generation (RAG) system designed to improve document understanding, information retrieval, and AI-powered question answering.

The Advanced RAG System combines multiple advanced retrieval techniques to find relevant information from documents and generate context-aware answers with source citations.

## 📌 About the Project

Traditional RAG systems often struggle with complex questions, irrelevant document retrieval, and incomplete context.

This project addresses these challenges by combining multiple retrieval strategies, result fusion, reranking, and contextual compression into a unified architecture.

The goal is to build a reliable and scalable RAG application that provides accurate answers grounded in source documents.

## ✨ Key Features

- **Multi-Query Retrieval:** Generates multiple search queries from a single user question.
- **Step-Back Retrieval:** Understands broader concepts behind specific questions.
- **Query Decomposition:** Breaks complex questions into smaller sub-questions.
- **HyDE:** Uses hypothetical documents to improve semantic retrieval.
- **Hybrid Search:** Combines keyword-based and vector-based search.
- **Reciprocal Rank Fusion (RRF):** Combines results from multiple retrieval strategies.
- **LLM Reranking:** Reorders retrieved documents based on relevance.
- **Contextual Compression:** Removes irrelevant information from retrieved context.
- **Source Citations:** Displays source documents used to generate answers.
- **Metadata Filtering:** Supports filtering retrieved documents using metadata.
- **Retrieval Evaluation:** Evaluates retrieval quality using relevant metrics.
- **Streamlit Interface:** Provides a user-friendly interface for interacting with the RAG system.

## 🏗️ Architecture

```text
                 USER
                  |
                  v
          STREAMLIT FRONTEND
                  |
                  v
           QUERY PROCESSING
                  |
                  v
       INTELLIGENT RETRIEVAL
                  |
       +----------+----------+
       |          |          |
       v          v          v
   Multi-Query  Step-Back   HyDE
       |          |          |
       +----------+----------+
                  |
                  v
             HYBRID SEARCH
                  |
                  v
          METADATA FILTERING
                  |
                  v
          RESULT FUSION (RRF)
                  |
                  v
            LLM RERANKING
                  |
                  v
        CONTEXTUAL COMPRESSION
                  |
                  v
           LLM ANSWER GENERATION
                  |
                  v
          ANSWER + SOURCES
```

### Document Ingestion Pipeline

```text
Document Upload
      |
      v
 Document Loader
      |
      v
  Text Splitting
      |
      v
 Embedding Model
      |
      v
    ChromaDB
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| LangChain | RAG orchestration |
| ChromaDB | Vector database |
| Hugging Face | Embedding models |
| Groq | LLM inference |
| Streamlit | Frontend interface |
| SQLite | Planned structured data storage |
| AWS S3 | Planned document storage |

*The planned technologies are part of the future multi-source architecture.*

## 📂 Project Structure

```text
advanced_rag_project/
│
├── frontend/
│   └── streamlit_app.py
│
├── documents/
│
├── tests/
│   └── evaluation/
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Adjust this structure to match the actual files in the repository.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shubham-web-ai/Advanced-RAG-System.git
```

### 2. Navigate to the project

```bash
cd Advanced-RAG-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file and add the API credentials required by your implementation.

For example:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API keys or `.env` file to GitHub.

### 7. Run the application

```bash
python main.py
```

To launch the Streamlit interface:

```bash
python -m streamlit run frontend/streamlit_app.py
```

## 📊 Development Roadmap

### Phase 1 – Intelligent Retrieval

- Advanced retrieval strategies
- Retrieval scores
- Metadata filtering
- Source citations
- Retrieval evaluation dataset
- Retrieval quality testing

### Phase 2 – Multi-Source RAG

- Query routing
- SQLite integration
- ChromaDB integration
- AWS S3 integration
- Multi-source retrieval and aggregation

### Phase 3 – Self-Correcting RAG

- Document grading
- Query rewriting
- Keyword extraction
- LangGraph conditional workflows
- Maximum three retrieval retries
- Answer quality evaluation

## 🎯 Project Goals

- Improve retrieval accuracy.
- Reduce irrelevant context.
- Generate document-grounded answers.
- Provide transparent source citations.
- Evaluate retrieval performance.
- Build a modular and extensible RAG architecture.

## 👨‍💻 Author

**Shubham Gupta**

B.Sc. Computer Science Student | MERN Stack Developer | Generative AI Enthusiast

GitHub: [@Shubham-web-ai](https://github.com/Shubham-web-ai)

---

⭐ If you find this project interesting, consider giving it a star!

**Advanced RAG System – Making Document Intelligence Smarter.**
