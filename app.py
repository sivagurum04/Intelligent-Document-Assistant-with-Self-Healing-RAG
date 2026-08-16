import os
import shutil
import tempfile

from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from src.pdf_loader import PDFLoader
from src.text_splitter import TextSplitter
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
from src.self_healing import SelfHealing


# ---------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------

load_dotenv()


# ---------------------------------------------------------
# Flask app
# ---------------------------------------------------------

app = Flask(__name__)

# Maximum upload size: 50 MB
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


# ---------------------------------------------------------
# Runtime upload directory
# ---------------------------------------------------------

UPLOAD_FOLDER = os.path.join(
    tempfile.gettempdir(),
    "intelligent_document_assistant"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------------------------------------------------
# Runtime RAG state
# ---------------------------------------------------------

_chain = None
_kb_error = None
_chunk_count = 0
_current_pdf_name = None


# ---------------------------------------------------------
# Allowed file types
# ---------------------------------------------------------

ALLOWED_EXTENSIONS = {"pdf"}


def allowed_file(filename):
    """Check whether the uploaded file is a PDF."""

    return (
        filename
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ---------------------------------------------------------
# Initialize RAG
# ---------------------------------------------------------

def initialize_rag(pdf_path):
    """
    Loads the uploaded PDF, splits the text, creates the vector store,
    creates the retriever, and builds the RAG chain.
    """

    global _chunk_count

    # -----------------------------------------------------
    # 1. Load PDF
    # -----------------------------------------------------

    loader = PDFLoader(pdf_path)
    text = loader.extract_text()

    if not text or not text.strip():
        raise ValueError(
            "No text could be extracted from the uploaded PDF."
        )

    # -----------------------------------------------------
    # 2. Split text
    # -----------------------------------------------------

    splitter = TextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError(
            "No text chunks were created from the uploaded PDF."
        )

    _chunk_count = len(chunks)

    # -----------------------------------------------------
    # 3. Create vector store
    # -----------------------------------------------------

    vector_store = VectorStore()

    db = vector_store.create_vector_store(chunks)

    # -----------------------------------------------------
    # 4. Create retriever
    # -----------------------------------------------------

    retriever = vector_store.get_retriever(db)

    # -----------------------------------------------------
    # 5. Create RAG pipeline
    # -----------------------------------------------------

    rag_pipeline = RAGPipeline()

    chain = rag_pipeline.create_chain(retriever)

    return chain


# ---------------------------------------------------------
# Build / rebuild knowledge base
# ---------------------------------------------------------

def load_pdf_into_rag(pdf_path, pdf_name):
    """
    Creates a new RAG knowledge base from the uploaded PDF.
    """

    global _chain
    global _kb_error
    global _current_pdf_name

    try:
        # Reset previous state
        _chain = None
        _kb_error = None

        # Build new RAG chain
        _chain = initialize_rag(pdf_path)

        # Store current document name
        _current_pdf_name = pdf_name

        return True, None

    except Exception as e:

        _chain = None
        _kb_error = str(e)

        return False, str(e)


# ---------------------------------------------------------
# HTML / CSS / JavaScript
# ---------------------------------------------------------

PAGE_TEMPLATE = """
<!doctype html>

<html lang="en">

<head>

<meta charset="utf-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1"
>

<title>
    Intelligent Document Assistant
</title>


<link
    rel="preconnect"
    href="https://fonts.googleapis.com"
>

<link
    href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap"
    rel="stylesheet"
>


<style>

:root {

    --ink: #1B2A41;

    --ink-soft: #4A5A72;

    --paper: #F6F1E6;

    --paper-raised: #FFFDF8;

    --folder: #DCC9A0;

    --folder-dark: #C7AF7C;

    --line: #C9BB9C;

    --amber: #B5662A;

    --green: #3F6B4A;

    --red: #A63D2F;

    --display: "Fraunces", Georgia, serif;

    --body: "Inter", -apple-system, sans-serif;

    --mono: "IBM Plex Mono", monospace;
}


* {
    box-sizing: border-box;
}


html,
body {

    margin: 0;

    padding: 0;

    background: var(--paper);

    color: var(--ink);

    font-family: var(--body);

    font-size: 16px;

    line-height: 1.5;
}


body {
    min-height: 100vh;
}


.folder-tab {

    background: var(--folder);

    border-bottom: 1px solid var(--folder-dark);

    padding: 10px 24px;

    display: flex;

    justify-content: space-between;

    align-items: center;

    font-family: var(--mono);

    font-size: 12px;

    letter-spacing: .08em;

    color: var(--ink-soft);
}


.tab-eyebrow {

    font-weight: 500;

    color: var(--ink);
}


.tab-number {

    opacity: .75;
}


.wrap {

    max-width: 1100px;

    margin: 0 auto;

    padding: 40px 24px 64px;
}


.masthead {

    margin-bottom: 36px;

    border-bottom: 2px solid var(--ink);

    padding-bottom: 20px;
}


.eyebrow {

    font-family: var(--mono);

    font-size: 12px;

    letter-spacing: .12em;

    text-transform: uppercase;

    color: var(--amber);

    margin: 0 0 10px;
}


.masthead h1 {

    font-family: var(--display);

    font-weight: 600;

    font-size: clamp(34px, 5vw, 52px);

    margin: 0 0 10px;

    letter-spacing: -.01em;
}


.subhead {

    font-size: 16px;

    color: var(--ink-soft);

    max-width: 65ch;

    margin: 0;
}


.grid {

    display: grid;

    grid-template-columns: 280px 1fr;

    gap: 28px;

    align-items: start;
}


@media (max-width: 800px) {

    .grid {

        grid-template-columns: 1fr;

    }

}


.dossier {

    background: var(--folder);

    border: 1px solid var(--folder-dark);

    border-radius: 3px;

    padding: 22px;

    position: sticky;

    top: 24px;
}


.dossier-header {

    display: flex;

    justify-content: space-between;

    align-items: center;
}


.dossier-label {

    font-family: var(--mono);

    font-size: 11px;

    letter-spacing: .1em;

    text-transform: uppercase;

    color: var(--ink-soft);
}


.status-dot {

    width: 9px;

    height: 9px;

    border-radius: 50%;

    display: inline-block;
}


.status-dot.ok {

    background: var(--green);

}


.status-dot.bad {

    background: var(--red);

}


.doc-name {

    font-family: var(--display);

    font-weight: 600;

    font-size: 20px;

    margin: 10px 0 2px;
}


.doc-path {

    font-family: var(--mono);

    font-size: 11px;

    color: var(--ink-soft);

    word-break: break-all;

    margin: 0;
}


.rule {

    height: 1px;

    background: var(--line);

    margin: 16px 0;
}


.field {

    display: flex;

    justify-content: space-between;

    font-size: 14px;

    margin-bottom: 8px;
}


.field-k {

    color: var(--ink-soft);
}


.field-v {

    font-weight: 600;
}


.field-v.ok {

    color: var(--green);
}


.field-v.bad {

    color: var(--red);
}


.error-note {

    font-family: var(--mono);

    font-size: 12px;

    color: var(--red);

    background: rgba(166,61,47,.08);

    border: 1px solid rgba(166,61,47,.25);

    border-radius: 3px;

    padding: 8px 10px;

    margin-top: 8px;
}


.stamp-list,
.process {

    margin: 10px 0 0;

    padding-left: 18px;

    font-size: 13px;

    color: var(--ink);
}


.stamp-list li,
.process li {

    margin-bottom: 6px;
}


.process {

    font-size: 12.5px;

    color: var(--ink-soft);
}


/* -------------------------------------------------------
   Upload area
------------------------------------------------------- */

.upload-box {

    margin-bottom: 28px;

    background: var(--paper-raised);

    border: 1px dashed var(--line);

    border-radius: 3px;

    padding: 20px;
}


.upload-title {

    font-family: var(--display);

    font-size: 21px;

    font-weight: 600;

    margin: 0 0 5px;
}


.upload-description {

    margin: 0 0 16px;

    color: var(--ink-soft);

    font-size: 14px;
}


.upload-row {

    display: flex;

    gap: 10px;

    align-items: center;

    flex-wrap: wrap;
}


.upload-row input[type="file"] {

    flex: 1;

    min-width: 220px;

    font-family: var(--body);

    font-size: 14px;

    padding: 9px;

    border: 1px solid var(--line);

    background: var(--paper);
}


.upload-row button {

    font-family: var(--body);

    font-weight: 600;

    font-size: 14px;

    padding: 11px 18px;

    background: var(--ink);

    color: var(--paper);

    border: none;

    border-radius: 2px;

    cursor: pointer;
}


.upload-row button:hover {

    background: var(--amber);
}


.upload-message {

    margin-top: 12px;

    font-family: var(--mono);

    font-size: 12px;
}


.upload-message.success {

    color: var(--green);
}


.upload-message.error {

    color: var(--red);
}


/* -------------------------------------------------------
   Thread
------------------------------------------------------- */

.thread-panel {

    background: var(--paper-raised);

    border: 1px solid var(--line);

    border-radius: 3px;

    display: flex;

    flex-direction: column;

    min-height: 520px;
}


.thread {

    flex: 1;

    padding: 24px;

    overflow-y: auto;

    max-height: 62vh;
}


.empty-state {

    height: 100%;

    display: flex;

    flex-direction: column;

    justify-content: center;

    align-items: center;

    text-align: center;

    color: var(--ink-soft);

    padding: 40px 0;
}


.empty-state p {

    margin: 4px 0;
}


.empty-state .hint {

    font-family: var(--mono);

    font-size: 13px;

    opacity: .8;
}


.entry {

    margin-bottom: 22px;

    animation: fadeIn .25s ease-out;
}


@keyframes fadeIn {

    from {

        opacity: 0;

        transform: translateY(4px);

    }

    to {

        opacity: 1;

        transform: translateY(0);

    }

}


.request-line {

    display: flex;

    gap: 10px;

    align-items: baseline;

    margin-bottom: 8px;
}


.req-label {

    font-family: var(--mono);

    font-size: 11px;

    letter-spacing: .08em;

    color: var(--amber);

    flex-shrink: 0;
}


.req-text {

    margin: 0;

    font-weight: 600;

    color: var(--ink);
}


.response-card {

    position: relative;

    background: var(--paper);

    border: 1px solid var(--line);

    border-left: 3px solid var(--ink);

    border-radius: 2px;

    padding: 14px 16px;
}


.resp-text {

    margin: 0;

    white-space: pre-wrap;

    color: var(--ink);
}


.resp-text.loading {

    color: var(--ink-soft);

    font-style: italic;
}


.stamp {

    position: absolute;

    top: -10px;

    right: 14px;

    font-family: var(--mono);

    font-size: 11px;

    font-weight: 500;

    letter-spacing: .1em;

    padding: 3px 10px;

    border-radius: 2px;

    transform: rotate(-4deg);

    border: 1.5px solid currentColor;

    background: var(--paper-raised);
}


.stamp.verified {

    color: var(--green);
}


.stamp.flagged {

    color: var(--red);
}


.stamp.pending {

    color: var(--ink-soft);

    border-style: dashed;
}


/* -------------------------------------------------------
   Ask bar
------------------------------------------------------- */

.ask-bar {

    display: flex;

    gap: 10px;

    padding: 16px 24px;

    border-top: 1px solid var(--line);
}


.ask-bar input {

    flex: 1;

    font-family: var(--body);

    font-size: 15px;

    padding: 11px 14px;

    border: 1px solid var(--line);

    border-radius: 2px;

    background: var(--paper);

    color: var(--ink);
}


.ask-bar input:focus {

    outline: 2px solid var(--amber);

    outline-offset: 1px;
}


.ask-bar button {

    font-family: var(--body);

    font-weight: 600;

    font-size: 14px;

    padding: 11px 20px;

    background: var(--ink);

    color: var(--paper);

    border: none;

    border-radius: 2px;

    cursor: pointer;
}


.ask-bar button:hover:not(:disabled) {

    background: var(--amber);
}


.ask-bar button:disabled {

    opacity: .5;

    cursor: not-allowed;
}


.foot {

    margin-top: 28px;

    text-align: center;

    font-family: var(--mono);

    font-size: 12px;

    color: var(--ink-soft);
}

</style>

</head>


<body>


<div class="folder-tab">

    <span class="tab-eyebrow">
        INTELLIGENT DOCUMENT ASSISTANT
    </span>

    <span class="tab-number">
        SELF-HEALING RAG
    </span>

</div>


<main class="wrap">


<header class="masthead">

    <p class="eyebrow">
        Self-Healing Retrieval-Augmented Generation
    </p>

    <h1>
        Intelligent Document Assistant
    </h1>

    <p class="subhead">
        Upload any PDF, ask questions about its contents,
        and receive an answer generated from the document
        and checked by the self-healing validation layer.
    </p>

</header>


<!-- =====================================================
     UPLOAD SECTION
===================================================== -->

<section class="upload-box">

    <h2 class="upload-title">
        Upload a document
    </h2>

    <p class="upload-description">
        Select any PDF file. Uploading a new document
        replaces the current knowledge base.
    </p>


    <form
        id="uploadForm"
        class="upload-row"
        enctype="multipart/form-data"
    >

        <input
            type="file"
            id="pdfFile"
            name="file"
            accept=".pdf,application/pdf"
            required
        >

        <button type="submit" id="uploadBtn">
            Upload &amp; Index PDF
        </button>

    </form>


    <div
        id="uploadMessage"
        class="upload-message"
    ></div>

</section>


<div class="grid">


<!-- =====================================================
     DOCUMENT INFORMATION
===================================================== -->

<aside class="dossier">


    <div class="dossier-header">

        <span class="dossier-label">
            Document on file
        </span>

        <span
            id="statusDot"
            class="status-dot {{ 'ok' if kb_loaded else 'bad' }}"
        ></span>

    </div>


    <p
        class="doc-name"
        id="documentName"
    >
        {{ pdf_name if pdf_name else "No PDF uploaded" }}
    </p>


    <p
        class="doc-path"
        id="documentPath"
    >
        {{ pdf_path if pdf_path else "Upload a PDF to begin." }}
    </p>


    <div class="rule"></div>


    <div class="field">

        <span class="field-k">
            Status
        </span>

        <span
            id="kbStatus"
            class="field-v {{ 'ok' if kb_loaded else 'bad' }}"
        >

            {% if kb_loaded %}
                Indexed &amp; ready
            {% else %}
                No document
            {% endif %}

        </span>

    </div>


    <div class="field">

        <span class="field-k">
            Chunks
        </span>

        <span
            id="chunkCount"
            class="field-v"
        >
            {{ chunk_count }}
        </span>

    </div>


    {% if kb_error %}

    <p
        class="error-note"
        id="errorNote"
    >
        {{ kb_error }}
    </p>

    {% else %}

    <p
        class="error-note"
        id="errorNote"
        style="display:none;"
    ></p>

    {% endif %}


    <div class="rule"></div>


    <span class="dossier-label">
        Working parts
    </span>


    <ul class="stamp-list">

        <li>LangChain</li>

        <li>FAISS</li>

        <li>HuggingFace Embeddings</li>

        <li>Ollama · Llama 3.2</li>

    </ul>


    <div class="rule"></div>


    <span class="dossier-label">
        How it works
    </span>


    <ol class="process">

        <li>
            Upload any PDF
        </li>

        <li>
            Extract and split document text
        </li>

        <li>
            Create embeddings and index them in FAISS
        </li>

        <li>
            Retrieve relevant passages
        </li>

        <li>
            Generate an answer using Ollama
        </li>

        <li>
            Self-check the generated answer
        </li>

    </ol>


</aside>


<!-- =====================================================
     CHAT / QUESTION SECTION
===================================================== -->

<section class="thread-panel">


    <div
        id="thread"
        class="thread"
    >

        <div
            class="empty-state"
            id="emptyState"
        >

            <p>
                No requests filed yet.
            </p>

            <p class="hint">
                Upload a PDF and ask a question.
            </p>

        </div>

    </div>


    <form
        id="askForm"
        class="ask-bar"
        autocomplete="off"
    >

        <input
            type="text"
            id="question"
            name="question"
            placeholder="Ask a question about the uploaded PDF..."
            {{ 'disabled' if not kb_loaded else '' }}
        >


        <button
            type="submit"
            id="askBtn"
            {{ 'disabled' if not kb_loaded else '' }}
        >
            Ask
        </button>

    </form>


</section>


</div>


<footer class="foot">

    Built with Flask · LangChain · FAISS ·
    HuggingFace · Ollama

</footer>


</main>


<!-- =====================================================
     CHAT ENTRY TEMPLATE
===================================================== -->

<template id="entryTemplate">

    <article class="entry">

        <div class="request-line">

            <span class="req-label">
                REQUEST
            </span>

            <p class="req-text"></p>

        </div>


        <div class="response-card">

            <span class="stamp"></span>

            <p class="resp-text"></p>

        </div>

    </article>

</template>


<script>

(function () {


    /* ---------------------------------------------------
       Upload elements
    --------------------------------------------------- */

    const uploadForm =
        document.getElementById("uploadForm");

    const pdfFile =
        document.getElementById("pdfFile");

    const uploadBtn =
        document.getElementById("uploadBtn");

    const uploadMessage =
        document.getElementById("uploadMessage");


    /* ---------------------------------------------------
       Document information
    --------------------------------------------------- */

    const documentName =
        document.getElementById("documentName");

    const documentPath =
        document.getElementById("documentPath");

    const kbStatus =
        document.getElementById("kbStatus");

    const chunkCount =
        document.getElementById("chunkCount");

    const statusDot =
        document.getElementById("statusDot");

    const errorNote =
        document.getElementById("errorNote");


    /* ---------------------------------------------------
       Chat elements
    --------------------------------------------------- */

    const form =
        document.getElementById("askForm");

    const input =
        document.getElementById("question");

    const btn =
        document.getElementById("askBtn");

    const thread =
        document.getElementById("thread");

    const emptyState =
        document.getElementById("emptyState");

    const entryTemplate =
        document.getElementById("entryTemplate");


    /* ---------------------------------------------------
       Upload PDF
    --------------------------------------------------- */

    uploadForm.addEventListener(
        "submit",
        async function (e) {

            e.preventDefault();


            if (!pdfFile.files.length) {

                uploadMessage.textContent =
                    "Please select a PDF file.";

                uploadMessage.className =
                    "upload-message error";

                return;

            }


            const file =
                pdfFile.files[0];


            if (
                !file.name.toLowerCase().endsWith(".pdf")
            ) {

                uploadMessage.textContent =
                    "Only PDF files are allowed.";

                uploadMessage.className =
                    "upload-message error";

                return;

            }


            const formData =
                new FormData();

            formData.append("file", file);


            uploadBtn.disabled = true;

            uploadBtn.textContent =
                "Uploading & Indexing...";


            uploadMessage.textContent =
                "Uploading PDF and building the knowledge base...";

            uploadMessage.className =
                "upload-message";


            try {

                const res =
                    await fetch(
                        "/upload",
                        {
                            method: "POST",
                            body: formData
                        }
                    );


                const data =
                    await res.json();


                if (data.ok) {


                    uploadMessage.textContent =
                        "PDF uploaded and indexed successfully.";

                    uploadMessage.className =
                        "upload-message success";


                    documentName.textContent =
                        data.filename;


                    documentPath.textContent =
                        "Runtime uploaded document";


                    kbStatus.textContent =
                        "Indexed & ready";

                    kbStatus.className =
                        "field-v ok";


                    chunkCount.textContent =
                        data.chunk_count;


                    statusDot.className =
                        "status-dot ok";


                    errorNote.style.display =
                        "none";


                    input.disabled = false;

                    btn.disabled = false;


                    input.focus();


                    /* Clear old conversation */

                    thread.innerHTML = "";

                    thread.appendChild(
                        emptyState
                    );

                    emptyState.style.display =
                        "flex";


                } else {


                    uploadMessage.textContent =
                        data.message ||
                        "PDF upload failed.";

                    uploadMessage.className =
                        "upload-message error";


                    kbStatus.textContent =
                        "Failed to index";

                    kbStatus.className =
                        "field-v bad";


                    statusDot.className =
                        "status-dot bad";


                    errorNote.textContent =
                        data.message || "";

                    errorNote.style.display =
                        "block";


                }


            } catch (err) {


                uploadMessage.textContent =
                    "ERROR: Could not reach the server.";

                uploadMessage.className =
                    "upload-message error";


            } finally {

                uploadBtn.disabled = false;

                uploadBtn.textContent =
                    "Upload & Index PDF";

            }

        }
    );


    /* ---------------------------------------------------
       Add chat entry
    --------------------------------------------------- */

    function addEntry(questionText) {


        if (emptyState) {

            emptyState.style.display =
                "none";

        }


        const node =
            entryTemplate.content.cloneNode(true);


        const entry =
            node.querySelector(".entry");


        const reqText =
            node.querySelector(".req-text");


        const respText =
            node.querySelector(".resp-text");


        const stamp =
            node.querySelector(".stamp");


        reqText.textContent =
            questionText;


        respText.textContent =
            "Searching the document and drafting an answer...";


        respText.classList.add(
            "loading"
        );


        stamp.textContent =
            "PENDING";


        stamp.classList.add(
            "pending"
        );


        thread.appendChild(node);


        thread.scrollTop =
            thread.scrollHeight;


        return entry;

    }


    /* ---------------------------------------------------
       Resolve chat entry
    --------------------------------------------------- */

    function resolveEntry(
        entry,
        ok,
        text,
        status
    ) {


        const respText =
            entry.querySelector(".resp-text");


        const stamp =
            entry.querySelector(".stamp");


        respText.classList.remove(
            "loading"
        );


        respText.textContent =
            text;


        stamp.classList.remove(
            "pending"
        );


        if (
            !ok ||
            status === "flagged"
        ) {


            stamp.textContent =
                "FLAGGED";


            stamp.classList.add(
                "flagged"
            );


        } else {


            stamp.textContent =
                "VERIFIED";


            stamp.classList.add(
                "verified"
            );

        }


        thread.scrollTop =
            thread.scrollHeight;

    }


    /* ---------------------------------------------------
       Ask question
    --------------------------------------------------- */

    form.addEventListener(
        "submit",
        async function (e) {


            e.preventDefault();


            const question =
                input.value.trim();


            if (!question) {

                return;

            }


            input.value = "";

            btn.disabled = true;


            const entry =
                addEntry(question);


            try {


                const res =
                    await fetch(
                        "/ask",
                        {
                            method: "POST",

                            headers: {
                                "Content-Type":
                                    "application/json"
                            },

                            body: JSON.stringify({
                                question: question
                            })
                        }
                    );


                const data =
                    await res.json();


                if (data.ok) {


                    resolveEntry(
                        entry,
                        true,
                        data.answer,
                        data.status
                    );


                } else {


                    resolveEntry(
                        entry,
                        false,
                        data.message ||
                            "Something went wrong.",
                        "flagged"
                    );

                }


            } catch (err) {


                resolveEntry(
                    entry,
                    false,
                    "ERROR: could not reach the server.",
                    "flagged"
                );


            } finally {


                btn.disabled = false;

                input.focus();

            }

        }
    );


})();

</script>


</body>

</html>
"""


# ---------------------------------------------------------
# Home route
# ---------------------------------------------------------

@app.route("/")
def index():

    return render_template_string(
        PAGE_TEMPLATE,

        pdf_name=_current_pdf_name,

        pdf_path=(
            "Runtime uploaded document"
            if _current_pdf_name
            else None
        ),

        kb_loaded=_chain is not None,

        kb_error=_kb_error,

        chunk_count=_chunk_count,
    )


# ---------------------------------------------------------
# Upload route
# ---------------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload_pdf():

    global _chain
    global _kb_error
    global _chunk_count
    global _current_pdf_name


    # -----------------------------------------------------
    # Check file
    # -----------------------------------------------------

    if "file" not in request.files:

        return jsonify({
            "ok": False,
            "message": "No file was uploaded."
        }), 400


    file = request.files["file"]


    if file.filename == "":

        return jsonify({
            "ok": False,
            "message": "No file was selected."
        }), 400


    # -----------------------------------------------------
    # Validate extension
    # -----------------------------------------------------

    if not allowed_file(file.filename):

        return jsonify({
            "ok": False,
            "message": "Only PDF files are allowed."
        }), 400


    # -----------------------------------------------------
    # Secure filename
    # -----------------------------------------------------

    filename = secure_filename(
        file.filename
    )


    # -----------------------------------------------------
    # Create runtime path
    # -----------------------------------------------------

    pdf_path = os.path.join(
        UPLOAD_FOLDER,
        filename
    )


    try:


        # -------------------------------------------------
        # Save uploaded PDF
        # -------------------------------------------------

        file.save(pdf_path)


        # -------------------------------------------------
        # Build RAG knowledge base
        # -------------------------------------------------

        success, error = load_pdf_into_rag(
            pdf_path,
            filename
        )


        if not success:


            return jsonify({
                "ok": False,
                "message":
                    f"Failed to process PDF: {error}"
            }), 500


        # -------------------------------------------------
        # Successful upload
        # -------------------------------------------------

        return jsonify({

            "ok": True,

            "message":
                "PDF uploaded and indexed successfully.",

            "filename":
                filename,

            "chunk_count":
                _chunk_count

        })


    except Exception as e:


        _chain = None

        _kb_error = str(e)

        _current_pdf_name = None

        _chunk_count = 0


        return jsonify({

            "ok": False,

            "message":
                f"ERROR: {str(e)}"

        }), 500


# ---------------------------------------------------------
# Ask route
# ---------------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask():


    data =request.get_json(force=True) or {}


    question =(data.get("question") or "").strip()


    # -----------------------------------------------------
    # Validate question
    # -----------------------------------------------------

    if not question:


        return jsonify({

            "ok": False,

            "message":
                "Please enter a question."

        }), 400


    # -----------------------------------------------------
    # Check knowledge base
    # -----------------------------------------------------

    if _chain is None:


        return jsonify({

            "ok": False,

            "message":
                "Please upload a PDF before asking questions."

        }), 400


    try:


        # -------------------------------------------------
        # Invoke RAG chain
        # -------------------------------------------------

        result =_chain.invoke({
                "input": question
            })


        # -------------------------------------------------
        # Get generated answer
        # -------------------------------------------------

        answer =result.get("answer", "")


        # -------------------------------------------------
        # Self-healing validation
        # -------------------------------------------------

        healer =SelfHealing()


        validated =healer.validate(answer)


        # -------------------------------------------------
        # Determine status
        # -------------------------------------------------

        validated_text =str(validated).strip()


        status = (
            "flagged"
            if validated_text.upper().startswith("ERROR")
            else "verified"
        )


        # -------------------------------------------------
        # Return answer
        # -------------------------------------------------

        return jsonify({

            "ok": True,

            "answer":
                validated,

            "status":
                status

        })


    except Exception as e:


        return jsonify({

            "ok": False,

            "message":
                f"ERROR: {str(e)}"

        }), 500


# ---------------------------------------------------------
# Run Flask application
# ---------------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )