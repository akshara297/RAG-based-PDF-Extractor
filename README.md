# PDF Extractor – AI Powered PDF Question Answering

A local AI-powered PDF question-answering application built using Python, Streamlit, ChromaDB, and Ollama.

Upload a PDF, ask questions about its content, and get answers based on the information available in the document.

## Features

- **PDF Text Extraction:** Extracts text from normal PDF files using PyPDF.
- **OCR Support:** Extracts text from scanned or image-based PDF pages using Tesseract OCR.
- **Text Chunking:** Splits extracted text into smaller overlapping chunks for better retrieval.
- **Vector Database:** Stores document chunks in ChromaDB.
- **Semantic Search:** Retrieves relevant content based on the meaning of the question.
- **AI-Powered Answers:** Uses a locally running Ollama model to generate answers.
- **Source References:** Displays the source filename and page number.
- **Relevance Filtering:** Avoids answering when the retrieved content is not sufficiently relevant.
- **Multiple PDFs:** Supports indexing and selecting multiple PDF documents.
- **Duplicate Handling:** Identifies documents using SHA-256 hashing.
- **Local Processing:** Documents and the language model are processed locally.

## Screenshots

### Home Screen
![Home Screen](screenshots/home.png)

### Question Answering
![Answer Screen](screenshots/answer.png)

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | User interface |
| PyPDF | PDF text extraction |
| Tesseract OCR | Scanned PDF text extraction |
| Poppler | PDF page rendering for OCR |
| ChromaDB | Vector database |
| Ollama | Local LLM |
| Qwen 2.5 (1.5B) | Language model |

## Project Structure

```text
pdf-extract/
│
├── app.py
├── pdf_extractor.py
├── requirements.txt
├── README.md
│
├── data/
│   └── chroma/
│
└── .venv/
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/akshara297/RAG-based-PDF-Extractor.git
cd pdf-extract
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the required model:

```bash
ollama pull qwen2.5:1.5b
```

Make sure Ollama is running before asking questions.

### 5. Install OCR Dependencies

Install:

- Tesseract OCR: https://github.com/UB-Mannheim/tesseract/wiki
- Poppler: https://github.com/oschwartz10612/poppler-windows/releases/

Configure the executable paths in `pdf_extractor.py` if they differ from the default Windows paths.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How It Works

1. Upload a PDF document.
2. The application extracts text from each page.
3. Scanned or image-based pages are processed using OCR when needed.
4. Extracted text is divided into overlapping chunks.
5. Chunks are converted into embeddings and stored in ChromaDB.
6. When a question is asked, relevant chunks are retrieved using semantic search.
7. Retrieved content is passed to the local Ollama model.
8. The application displays an answer along with source references.

## Current Limitations

- OCR currently supports English (`eng`).
- OCR accuracy depends on the quality of the scanned document.
- Answer quality depends on the retrieved content and the selected language model.
- Processing large PDFs may take longer.
- The application currently supports document-based question answering, not PDF summarization.

## Future Improvements

- Support for multiple OCR languages.
- Improved retrieval and ranking.
- PDF summarization.
- Better handling of complex PDF layouts.

## Author

Developed as a hands-on project to explore PDF processing, OCR, vector databases, semantic search, and local LLM integration using Python.
