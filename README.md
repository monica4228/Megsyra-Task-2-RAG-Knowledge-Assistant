# ECE RAG Knowledge Assistant – Task 2

## Project Overview

The ECE RAG Knowledge Assistant is an AI-powered application that helps engineering students find answers from their study materials.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDF documents and generate answers using Google's Gemini API.

## Features

1. **Multiple PDF Support:** Reads and processes multiple PDF study materials.
2. **Text Extraction:** Extracts text from PDF documents using PyPDF.
3. **Text Chunking:** Divides large documents into smaller sections for efficient retrieval.
4. **Embedding Generation:** Converts text chunks into numerical vectors using Gemini Embeddings.
5. **Vector Storage:** Stores document chunks and embeddings locally using NumPy.
6. **Semantic Search:** Finds relevant information using cosine similarity.
7. **AI Question Answering:** Generates answers using retrieved study material and Gemini.
8. **Permanent Storage:** Saves processed document data so it can be reused without generating embeddings again.

## Technologies Used

- Python
- Google Gemini API
- Gemini Embedding Model
- Google Gen AI SDK
- NumPy
- PyPDF
- python-dotenv
- Git and GitHub
- Visual Studio Code

## Project Structure

```text
Megsyra-Task-2-RAG-Knowledge-Assistant/
│
├── backend/
│   ├── config.py
│   ├── document_manager.py
│   └── main.py
│
├── documents/
│   └── PDF study materials
│
├── vector_store/
│   └── Saved
