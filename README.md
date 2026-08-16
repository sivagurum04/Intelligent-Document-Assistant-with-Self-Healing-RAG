# Intelligent Document Assistant with Self-Healing RAG

An AI-powered document question-answering system that allows users to **upload any PDF at runtime** and ask natural-language questions about its contents.

The application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from the uploaded document before generating an answer. A self-healing validation layer checks the generated response before presenting it to the user.

---

## 🚀 Features

* 📄 Upload **any PDF document** at runtime
* 🔍 Extract text automatically from uploaded PDFs
* ✂️ Split documents into overlapping text chunks
* 🧠 Generate vector embeddings using HuggingFace
* ⚡ Store and search document vectors using FAISS
* 🔎 Retrieve the most relevant document passages
* 🤖 Generate answers using Ollama and Llama 3.2
* 🔗 Use LangChain to orchestrate the RAG pipeline
* 🛡️ Self-healing answer validation
* 🌐 Flask-based web interface
* 📱 Responsive web UI
* 🔄 Upload a new PDF to replace the current knowledge base
* 🔐 No external LLM API is required when using Ollama locally

---

# 🏗️ Architecture

```text
                    ┌─────────────────────┐
                    │       User          │
                    │                     │
                    │ Upload PDF / Ask Q  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Flask Web App    │
                    └──────────┬──────────┘
                               │
                      Upload PDF
                               │
                               ▼
                    ┌─────────────────────┐
                    │     PDF Loader      │
                    │       pypdf          │
                    └──────────┬──────────┘
                               │
                         Extract Text
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Text Splitter    │
                    │                     │
                    │ Chunk: 500          │
                    │ Overlap: 100        │
                    └──────────┬──────────┘
                               │
                             Chunks
                               │
                               ▼
                    ┌─────────────────────┐
                    │ HuggingFace         │
                    │ Embeddings           │
                    └──────────┬──────────┘
                               │
                          Vector Data
                               │
                               ▼
                    ┌─────────────────────┐
                    │       FAISS         │
                    │    Vector Store     │
                    └──────────┬──────────┘
                               │
                           Retriever
                               │
                               ▼
                    ┌─────────────────────┐
                    │     LangChain       │
                    │    RAG Pipeline     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │       Ollama        │
                    │      Llama 3.2       │
                    └──────────┬──────────┘
                               │
                         Generated Answer
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Self-Healing     │
                    │     Validation      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │       User          │
                    │   Verified Answer   │
                    └─────────────────────┘
```

---

# 🔄 How the System Works

## 1. Upload PDF

The user selects any PDF from the browser.

Example:

```text
Employee_Handbook.pdf
Annual_Report.pdf
Company_Policy.pdf
Research_Paper.pdf
Technical_Manual.pdf
```

The application does not require a predefined PDF path.

---

## 2. PDF Text Extraction

The uploaded document is passed to the PDF loader.

```text
PDF
 ↓
PDFLoader
 ↓
Extracted text
```

The application uses `pypdf` to extract text from the document.

---

## 3. Text Splitting

Large documents are divided into smaller chunks.

Current configuration:

```text
Chunk size: 500
Chunk overlap: 100
```

The overlap helps preserve context between neighboring chunks.

Example:

```text
Document
   ↓
Chunk 1
   ↓
Chunk 2
   ↓
Chunk 3
   ↓
Chunk 4
```

---

## 4. Embeddings

Each text chunk is converted into a numerical vector using a HuggingFace embedding model.

Conceptually:

```text
"Employees are entitled to 20 days of leave."
                         ↓
                  Embedding Model
                         ↓
             [0.12, -0.42, 0.83, ...]
```

These vectors allow the system to search for semantically relevant information.

---

## 5. FAISS Vector Store

The embeddings are stored in FAISS.

FAISS provides efficient similarity search.

When a user asks:

```text
"What is the leave policy?"
```

the question is converted into an embedding and compared against the document chunks.

The most relevant chunks are retrieved.

---

## 6. Retrieval

The retriever finds the document passages that are most relevant to the user's question.

Conceptually:

```text
User Question
      ↓
Question Embedding
      ↓
FAISS Similarity Search
      ↓
Top Relevant Chunks
```

---

## 7. Generation

The retrieved chunks are passed to the RAG pipeline.

Ollama runs the local Llama 3.2 model.

```text
Question
   +
Retrieved Context
   ↓
Llama 3.2
   ↓
Answer
```

The model is instructed to answer using the retrieved document context rather than relying entirely on its general knowledge.

---

## 8. Self-Healing Validation

The generated answer passes through the `SelfHealing` component.

The validation layer checks whether an answer was actually generated.

If an answer is empty or invalid, the system can return a controlled fallback instead of displaying an unusable response.

Example:

```text
Generated Answer
       ↓
SelfHealing.validate()
       ↓
 ┌───────────────┐
 │ Valid Answer? │
 └───────┬───────┘
         │
    ┌────┴────┐
    │         │
   YES        NO
    │         │
    ▼         ▼
 VERIFIED   FLAGGED
```

---

# 📁 Project Structure

Recommended project structure:

```text
Intelligent Document Assistant with Self-Healing RAG/
│
├── app.py
│
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── data/
│
└── src/
    │
    ├── __init__.py
    ├── pdf_loader.py
    ├── text_splitter.py
    ├── embedding_model.py
    ├── vector_store.py
    ├── rag_pipeline.py
    ├── self_healing.py
    └── prompt.py
```

---

# 🧩 Main Components

## `app.py`

The Flask application.

Responsibilities:

* Start the web server
* Display the user interface
* Accept PDF uploads
* Build the RAG knowledge base
* Receive user questions
* Invoke the RAG pipeline
* Return answers to the browser

---

## `src/pdf_loader.py`

Responsible for extracting text from PDFs.

Example responsibility:

```text
PDF → Extracted Text
```

---

## `src/text_splitter.py`

Responsible for dividing extracted text into manageable chunks.

Current configuration:

```python
chunk_size=500
chunk_overlap=100
```

---

## `src/embedding_model.py`

Responsible for converting text into vector embeddings.

Recommended local embedding model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

---

## `src/vector_store.py`

Responsible for:

* Creating embeddings
* Creating the FAISS vector store
* Creating the retriever
* Returning relevant document chunks

---

## `src/rag_pipeline.py`

Responsible for connecting:

```text
Retriever
     +
Prompt
     +
LLM
     ↓
RAG Chain
```

The project uses Ollama with:

```text
llama3.2
```

---

## `src/prompt.py`

Contains the instructions given to the LLM.

The prompt should instruct the model to:

* Use the retrieved document context
* Answer the user's question
* Avoid inventing unsupported information
* Clearly state when the information cannot be found

---

## `src/self_healing.py`

Responsible for validating the generated response.

It acts as a safety/quality layer between:

```text
LLM
 ↓
Self-Healing
 ↓
User
```

---

# 🛠️ Technology Stack

| Technology          | Purpose                   |
| ------------------- | ------------------------- |
| Python              | Core programming language |
| Flask               | Web application framework |
| LangChain           | RAG orchestration         |
| FAISS               | Vector similarity search  |
| HuggingFace         | Text embeddings           |
| Ollama              | Local LLM runtime         |
| Llama 3.2           | Language model            |
| pypdf               | PDF text extraction       |
| HTML/CSS/JavaScript | Frontend                  |
| python-dotenv       | Environment configuration |

---

# 💻 Requirements

Before running the project, install:

* Python 3.10+
* Ollama
* Llama 3.2 model
* Required Python packages

---

# 📦 Installation

## 1. Clone or download the project

Place the project somewhere on your computer.

Example:

```text
D:\project\Intelligent Document Assistant with Self-Healing RAG
```

---

## 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

You should see something similar to:

```text
(venv) PS D:\project\Intelligent Document Assistant with Self-Healing RAG>
```

---

# 📥 Install Dependencies

Create a `requirements.txt` file containing the required packages.

Then run:

```powershell
pip install -r requirements.txt
```

If you are installing the main packages manually:

```powershell
pip install flask
pip install python-dotenv
pip install pypdf
pip install langchain
pip install langchain-classic
pip install langchain-community
pip install langchain-ollama
pip install faiss-cpu
pip install sentence-transformers
```

---

# 🤖 Install and Configure Ollama

Install Ollama on your machine.

Verify that it is available:

```powershell
ollama --version
```

Then download Llama 3.2:

```powershell
ollama pull llama3.2
```

Test it:

```powershell
ollama run llama3.2
```

If the model responds, Ollama is ready.

Exit the model with:

```text
/bye
```

---

# ⚙️ Environment Variables

If your application does not require any external API, you may not need a `.env` file.

However, keeping configuration in `.env` is recommended for future expansion.

Example:

```env
# Future API configuration can be added here

# Example:
# GOOGLE_API_KEY=your_key
```

Do **not** commit API keys or secrets to GitHub.

---

# ▶️ Running the Application

Activate your virtual environment:

```powershell
venv\Scripts\activate
```

Start Flask:

```powershell
python app.py
```

You should see something similar to:

```text
* Running on http://127.0.0.1:5000
```

Open the displayed address in your browser.

---

# 📄 Using the Application

## Step 1 — Upload a PDF

Click:

```text
Upload & Index PDF
```

Select a PDF.

For example:

```text
employee_handbook.pdf
```

---

## Step 2 — Wait for indexing

The application will:

```text
Upload PDF
     ↓
Extract text
     ↓
Split text
     ↓
Generate embeddings
     ↓
Create FAISS index
     ↓
Create retriever
     ↓
Create RAG chain
```

Once complete, the interface will display:

```text
Indexed & ready
```

---

## Step 3 — Ask a question

Example:

```text
What is the leave policy?
```

Or, if you uploaded a technical document:

```text
What are the system requirements?
```

Or for a research paper:

```text
What is the main conclusion of this paper?
```

The assistant answers based on the uploaded document.

---

# 🔄 Uploading Another PDF

The application supports replacing the current document.

For example:

```text
Upload:
Employee_Handbook.pdf
```

Ask questions.

Then upload:

```text
Company_Policy.pdf
```

The application rebuilds the knowledge base for the new document.

The new questions will use the newly uploaded PDF.

---

# 🧠 RAG vs Normal LLM

A normal LLM works approximately like:

```text
Question
   ↓
LLM
   ↓
Answer
```

The Intelligent Document Assistant uses:

```text
Question
   ↓
Retriever
   ↓
Relevant Document Content
   ↓
LLM
   ↓
Self-Healing Validation
   ↓
Answer
```

This reduces the likelihood of the model answering purely from its general knowledge.

---

# 🛡️ Self-Healing RAG

The project is called **Self-Healing RAG** because it includes a validation layer after generation.

Basic flow:

```text
Retrieve
   ↓
Generate
   ↓
Validate
   ↓
Return
```

If the generated answer is empty or invalid:

```text
Invalid Answer
      ↓
Self-Healing Layer
      ↓
Controlled Fallback
```

This makes the system more robust than a basic RAG implementation.

---

# ⚡ Performance Considerations

The current implementation creates a new FAISS index whenever a PDF is uploaded.

For a small or medium PDF this is acceptable.

For very large documents, future improvements could include:

* Persistent FAISS indexes
* Incremental indexing
* Background document processing
* Streaming LLM responses
* Metadata filtering
* Page-level retrieval
* Hybrid search
* Re-ranking
* Caching embeddings
* Asynchronous processing

---

# 🔐 Security Considerations

For production deployment, additional security should be implemented.

Recommended improvements:

* Validate uploaded file types
* Limit upload size
* Sanitize filenames
* Store uploaded files outside the public web directory
* Add authentication
* Add authorization
* Scan uploaded documents
* Rate-limit API endpoints
* Protect against malicious PDFs
* Avoid exposing internal exception details
* Use HTTPS
* Add logging and monitoring

The current application already uses:

```python
secure_filename()
```

and limits uploads to:

```text
50 MB
```

---

# 🐛 Troubleshooting

## Ollama command not found

Check whether Ollama is installed.

Run:

```powershell
ollama --version
```

If it is not recognized, restart PowerShell after installing Ollama.

---

## Llama 3.2 model not found

Run:

```powershell
ollama pull llama3.2
```

Then test:

```powershell
ollama run llama3.2
```

---

## PDF produces no text

Some PDFs are scanned images rather than text-based PDFs.

For scanned PDFs, OCR support may be required.

Future OCR support could use:

```text
Tesseract
```

or another OCR solution.

---

## FAISS installation error

Try:

```powershell
pip install faiss-cpu
```

inside the activated virtual environment.

---

## Embedding model download problem

The HuggingFace embedding model may need to be downloaded the first time it is used.

After the initial download, it can be reused locally depending on the configuration.

---

## Answer is empty

Check:

1. The PDF contains extractable text.
2. The document was successfully indexed.
3. FAISS contains chunks.
4. Ollama is running.
5. `llama3.2` is installed.
6. The RAG chain is returning an `answer` field.

---

# 📊 Example Workflow

Suppose the user uploads:

```text
Machine_Learning_Research.pdf
```

The system processes:

```text
Machine_Learning_Research.pdf
            ↓
        PDF Loader
            ↓
      Extracted Text
            ↓
       Text Splitter
            ↓
        500-token-ish
          chunks
            ↓
    HuggingFace Embeddings
            ↓
          FAISS
            ↓
        Retriever
```

The user asks:

```text
"What algorithm does the paper propose?"
```

Then:

```text
Question
   ↓
Retriever
   ↓
Relevant sections
   ↓
Llama 3.2
   ↓
Generated answer
   ↓
Self-Healing validation
   ↓
Verified response
```

---

# 🚀 Future Enhancements

The project can be extended into a production-grade document intelligence platform.

Possible enhancements:

### Multiple PDF Support

Allow users to upload multiple documents simultaneously.

```text
PDF 1 ─┐
PDF 2 ─┼──→ Unified Vector Store
PDF 3 ─┘
```

### Document Metadata

Store:

* Filename
* Page number
* Upload date
* Document type
* Chunk ID

This allows answers to include sources.

### Source Citations

The assistant could respond:

```text
According to the document, employees receive 20 days
of annual leave.

Source:
Employee_Handbook.pdf
Page 12
```

### Conversation Memory

Allow users to ask follow-up questions:

```text
User:
What is the leave policy?

Assistant:
The document provides...

User:
How many days can an employee carry forward?

Assistant:
According to the same document...
```

### Hybrid Search

Combine:

```text
Vector Search
      +
Keyword Search
      ↓
Better Retrieval
```

### Reranking

Retrieve several candidate chunks and use a reranker to select the most relevant passages before sending them to the LLM.

### OCR

Support scanned PDFs and image-based documents.

### Authentication

Add user accounts and private document collections.

---

# 🎯 Project Objective

The objective of this project is to build an **Intelligent Document Assistant** that can understand and answer questions from arbitrary PDF documents using Retrieval-Augmented Generation.

The system combines:

```text
Document Processing
        +
Semantic Search
        +
Large Language Models
        +
Self-Healing Validation
```

to provide a reliable document question-answering experience.

---

# 👨‍💻 Author

**Intelligent Document Assistant with Self-Healing RAG**

Built using:

```text
Python
Flask
LangChain
FAISS
HuggingFace
Ollama
Llama 3.2
```

---

# 📜 License

This project is intended for educational, experimental, and development purposes.

Add an appropriate open-source license such as MIT if you plan to distribute the project publicly.
