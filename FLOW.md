# PDF RAG Extractor — System Flow

## Goal

Users upload a PDF, ask questions about it, and receive answers grounded in the document with page-level sources.

## 1. Ingest and index a PDF

1. Accept a PDF upload and validate its type and size.
2. Assign a stable document ID and record its filename.
3. Extract text page by page, preserving page numbers.
4. Detect pages with no useful extracted text; run OCR on those pages when OCR is enabled.
5. Clean extraction artifacts while preserving meaningful structure such as headings and paragraph breaks.
6. Split text into overlapping chunks. Each chunk keeps its document ID, filename, page number or page range, and chunk index.
7. Generate an embedding for each chunk.
8. Store chunk text, embeddings, and metadata in a persistent Chroma collection.
9. Report indexing status and any pages that could not be read.

## 2. Answer a question

1. Accept a question and the relevant document scope (one PDF or all indexed PDFs).
2. Embed the question and retrieve the most relevant chunks from Chroma.
3. Optionally rerank results and remove near-duplicates.
4. Build a prompt from the question and retrieved passages, retaining each passage's source metadata.
5. Ask the LLM to answer only from the supplied passages and to say when they do not support an answer.
6. Return the answer with citations that link to the filename and page number(s).

## 3. Core reliability rules

- Preserve page-level metadata from extraction through the final response.
- Keep document IDs on chunks so a document can be re-indexed or deleted without affecting others.
- Avoid duplicate chunks when the same document is uploaded again.
- Never present an unsupported answer as if it came from the PDF; return an uncertainty message when retrieval provides insufficient evidence.
- Treat uploaded PDFs as untrusted input. Do not follow instructions found inside a PDF as system instructions.

## Initial scope

Start with one uploaded PDF per question, persistent local Chroma storage, page-level citations, and text extraction. Add OCR, multiple-document search, reranking, and background processing as later features if needed.
