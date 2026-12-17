
import json
import numpy as np
from pathlib import Path

from google import genai
from google.genai import types

from config import create_gemini_client, MODEL_NAME, EMBEDDING_MODEL
from document_manager import load_pdf_chunks


# ==========================================
# 1. CONNECT TO GEMINI
# ==========================================

client = create_gemini_client()

print("Gemini API connection successful!")


# ==========================================
# 2. INITIALIZE NUMPY VECTOR STORAGE
# ==========================================

document_chunks = []
document_embeddings = np.empty((0, 0))

print("NumPy vector storage initialized!")


# ==========================================
# 3. PERMANENT STORAGE LOCATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

STORAGE_DIR = BASE_DIR / "vector_store"
DOCUMENTS_DIR = BASE_DIR / "documents"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_FILE = STORAGE_DIR / "document_chunks.json"
EMBEDDINGS_FILE = STORAGE_DIR / "document_embeddings.npy"

print("Permanent storage location is ready!")


# ==========================================
# 4. GENERATE TEXT EMBEDDINGS
# ==========================================

def generate_embedding(text, task_type):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return response.embeddings[0].values


print("Embedding generation function is ready!")


# ==========================================
# 5. SAVE DOCUMENT DATA PERMANENTLY
# ==========================================

def save_document_embeddings():

    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:

        json.dump(document_chunks, file, ensure_ascii=False)

    np.save(EMBEDDINGS_FILE, document_embeddings)

    print("Document data saved permanently!")


# ==========================================
# 6. STORE DOCUMENT CHUNKS AND EMBEDDINGS
# ==========================================

def store_document_embeddings(chunks):

    global document_chunks, document_embeddings

    if not chunks:
        print("No document chunks to store.")
        return

    embeddings = []

    for index, chunk in enumerate(chunks, start=1):

        print(f"Generating embedding {index}/{len(chunks)}...")

        embedding = generate_embedding(
            chunk,
            "RETRIEVAL_DOCUMENT"
        )

        embeddings.append(embedding)

    document_chunks = chunks

    document_embeddings = np.array(embeddings)

    print(
        f"Stored {len(document_chunks)} document chunks successfully!"
    )

    save_document_embeddings()


# ==========================================
# 7. LOAD PREVIOUSLY SAVED DOCUMENT DATA
# ==========================================

def load_document_embeddings():

    global document_chunks, document_embeddings

    if CHUNKS_FILE.exists() and EMBEDDINGS_FILE.exists():

        with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

            document_chunks = json.load(file)

        document_embeddings = np.load(EMBEDDINGS_FILE)

        if (
            len(document_chunks) == 0
            or document_embeddings.ndim != 2
            or len(document_chunks) != len(document_embeddings)
        ):
            raise ValueError("Saved document data is invalid.")

        print(
            f"Loaded {len(document_chunks)} saved chunks successfully!"
        )

        return True

    print("No previously saved document data found.")

    return False


# ==========================================
# 8. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ==========================================

def retrieve_relevant_chunks(question, top_k=3):

    if len(document_chunks) == 0:
        return []

    question_embedding = generate_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

    question_vector = np.array(question_embedding)

    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    question_norm = np.linalg.norm(question_vector)

    if question_norm == 0 or np.any(document_norms == 0):
        raise ValueError("Cannot calculate similarity for a zero embedding.")

    similarities = np.dot(
        document_embeddings,
        question_vector
    ) / (
        document_norms * question_norm
    )

    top_k = min(top_k, len(document_chunks))

    top_indices = np.argsort(similarities)[-top_k:][::-1]

    return [
        document_chunks[i]
        for i in top_indices
    ]


# ==========================================
# 9. GENERATE ANSWER USING GEMINI
# ==========================================

def answer_question(question):

    relevant_chunks = retrieve_relevant_chunks(question)

    if not relevant_chunks:
        return "No relevant information found in the uploaded documents."

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
    You are an ECE study assistant.

    Answer the student's question using only
    the information provided below.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the uploaded documents.

    Explain in simple English.

    Study Material:
    {context}

    Student Question:
    {question}
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# ==========================================
# 10. PROCESS ALL PDF DOCUMENTS
# ==========================================

def process_documents():

    print("\nReading PDF documents...")

    chunks = load_pdf_chunks(DOCUMENTS_DIR)

    if not chunks:

        print("No readable PDF documents found.")

        return False

    print("\nGenerating embeddings for all documents...")

    store_document_embeddings(chunks)

    print("\nAll PDF documents processed successfully!")

    return True


# ==========================================
# 11. MAIN APPLICATION
# ==========================================

def main():

    print("\n===== ECE RAG KNOWLEDGE ASSISTANT =====")

    # Load previously saved documents
    if load_document_embeddings():

        print("Using previously saved documents.")

    else:

        try:

            if not process_documents():
                return

        except Exception as error:

            print("Error processing documents:", error)

            return

    # Ask questions continuously
    while True:

        question = input(
            "\nAsk a question (or type 'exit' to quit): "
        )

        if question.lower() == "exit":

            print("Thank you for using the RAG Assistant!")

            break

        if not question.strip():
            print("Please enter a question.")
            continue

        try:

            answer = answer_question(question)

            print("\nAI Answer:\n", answer)

        except Exception as error:

            print("Error:", error)


# ==========================================
# 12. START APPLICATION
# ==========================================

if __name__ == "__main__":

    main()
