# **Self‑Healing RAG Agent (LangGraph + Groq + ChromaDB)**

A local data + cloud LLM, self‑healing Retrieval‑Augmented Generation (RAG) system built with:

- **LangGraph** for agent workflow orchestration  
- **Groq LLMs** for ultra‑fast inference  
- **ChromaDB** for local vector search  
- **LangChain** for document loading and splitting  

This project includes:

1. A **document ingestion pipeline** (`ingest.py`)
2. A **self‑healing RAG agent** (`rag_agent.py`)
3. A simple **CLI interface** for asking questions
4. **Token usage tracking + cost estimation** for Groq production pricing

The agent automatically retries failed answers by rewriting the question and re‑querying the vector store, up to two times.

---

## 🚀 Features

### **Self‑Healing RAG Loop**
The agent follows this flow:

```
User Question
      ↓
Retrieve relevant documents from ChromaDB
      ↓
Generate answer using Groq LLM
      ↓
Grade grounding (PASS / FAIL)
      ↓
If PASS → return answer
If FAIL → rewrite question → retry (max 2)
      ↓
If still FAIL → return “I don’t know”
```

### **Local Vector Store**
All embeddings and documents are stored locally using **ChromaDB PersistentClient**.

### **Fast LLM Inference**
Uses **Groq’s Llama‑3.3‑70B** for:

- Answer generation  
- Answer grading  
- Question rewriting  

### **Token Tracking + Cost Estimation**
Every LLM call tracks:

- **Input tokens**
- **Output tokens**

At the end of each query, the agent prints:

- Total input tokens
- Total output tokens
- Estimated cost using Groq's production pricing:
    - **$0.59 per 1M input tokens**
    - **$0.79 per 1M output tokens**

This makes it easy to understand how much a production deployment would cost and enables future integration with a web dashboard or analytics system.

### **Command‑Line Interface**
Ask questions directly from your terminal:

```bash
uv run rag_agent.py "What does the system do when X happens"
```

---

## 📁 Project Structure

```
.
├── docs/                # Your .txt source documents
├── chroma_db/           # Auto-created persistent vector store
├── ingest.py            # Document ingestion pipeline
├── rag_agent.py         # Self-healing RAG agent
├── README.md            # This file
└── .env                 # Contains GROQ_API_KEY
```

---

## 📦 Installation

### 1. Install dependencies using uv
```bash
uv sync
```

### 2. Create a `.env` file
```
GROQ_API_KEY=your_api_key_here
```

Make sure the file is saved as **UTF‑8**, not UTF‑16.

---

## 📚 Ingest Documents

Place your `.txt` files inside the `docs/` folder.

Then run:

```bash
uv run ingest.py
```

This will:

- Load all `.txt` files  
- Split them into overlapping chunks  
- Store them in ChromaDB  

You only need to run ingestion again when your documents change.

---

## 🤖 Run the RAG Agent

### Ask a question directly:
```bash
uv run rag_agent.py "Explain the system architecture"
```

### Or run interactively:
```bash
uv run rag_agent.py
```

---

## 🧠 How the Self‑Healing Loop Works

The agent attempts to answer your question using only the retrieved documents.

If the answer is **not grounded** in the documents:

1. The agent rewrites the question  
2. Retrieves again  
3. Generates a new answer  
4. Grades again  

After **2 failed retries**, it returns:

> “I’m sorry — I could not find enough information in the documents to answer that.”

This prevents hallucinations and ensures trustworthy responses.

---

## 🛠️ Technologies Used

- **LangGraph** — deterministic agent workflows  
- **Groq LLMs** — extremely fast inference  
- **ChromaDB** — local vector search  
- **LangChain** — document loading + splitting  
- **uv** — fast Python package manager & runner  

---

## 🧪 Example Workflow

```
$ uv run rag_agent.py "How does the fail handler work?"

[RETRIEVE] Found 3 chunks.
[GENERATE] Answer generated.
[GRADE] FAIL

[REWRITE] Attempting rewrite #1
[RETRIEVE] Found 3 chunks.
[GENERATE] Answer generated.
[GRADE] PASS

[FINAL ANSWER]
...

[TOKEN USAGE]
Input tokens:  602
Output tokens: 49

[ESTIMATED COST (Production Tier)]
Input cost:  $0.000355
Output cost: $0.000039
Total cost:  $0.000394
```

---

## 📝 Notes

- ChromaDB uses its **built‑in embedding model**, so no external embedding API is required.  
- All documents stay local, however the prompts are sent to Groq's servers for inference, including:
    - the question
    - the retrieved document chunks
    - the rewritten question (if generated)
    - the grading prompt
    - the answer generation prompt
- The agent is deterministic (`temperature=0`) to maximize grounding accuracy.

---

## 📄 License

MIT License — free to use, modify, and build upon.

---
