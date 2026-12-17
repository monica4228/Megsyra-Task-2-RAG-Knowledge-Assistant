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
│   └── Saved document chunks and embeddings
│
├── Screenshots/
├── Report/
│
├── .gitignore
└── requirements.txt
```

## How It Works

### Document Processing

1. Reads PDF documents from the documents folder.
2. Extracts text from each PDF.
3. Splits the extracted text into smaller chunks.
4. Generates embeddings for each chunk.
5. Stores the chunks and embeddings locally.

### Question Answering

1. Accepts a question from the student.
2. Generates an embedding for the question.
3. Compares the question embedding with stored document embeddings using cosine similarity.
4. Retrieves the most relevant chunks.
5. Sends the retrieved information and question to Gemini.
6. Generates an answer based on the uploaded study materials.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/monica4228/Megsyra-Task-2-RAG-Knowledge-Assistant.git
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure API Key

Create a `.env` file inside the backend folder.

Add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

Never upload your `.env` file to GitHub.

### 4. Add Study Materials

Place your PDF study materials inside the `documents` folder.

### 5. Run the Application

```bash
python backend/main.py
```

## Testing

The application was tested using two ECE study material PDFs.

- Successfully processed 2 PDF documents.
- Generated 97 text chunks.
- Generated embeddings for all 97 chunks.
- Saved document data permanently.
- Successfully retrieved relevant information and answered questions about topics such as Zener diodes.

## Learning Outcomes

Through this project, I learned:

- Fundamentals of Retrieval-Augmented Generation (RAG).
- PDF text extraction and document processing.
- Text chunking and embeddings.
- Semantic search using cosine similarity.
- Local vector storage using NumPy.
- Integration of Gemini API for AI-powered question answering.

## Future Enhancements

- Display the source PDF for each answer.
- Add support for more document formats.
- Improve retrieval accuracy.
- Develop a user-friendly interface.

## Acknowledgement

Developed as part of the AI/ML internship at **Megsyra Solutions**.
