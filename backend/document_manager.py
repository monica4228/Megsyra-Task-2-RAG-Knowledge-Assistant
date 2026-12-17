
from pathlib import Path
from pypdf import PdfReader


# Read all PDF documents from the documents folder
def load_pdf_chunks(documents_dir, chunk_size=1000, overlap=200):

    documents_dir = Path(documents_dir)

    pdf_files = list(documents_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return []

    all_chunks = []

    print(f"\nFound {len(pdf_files)} PDF document(s).")

    for pdf_path in pdf_files:

        print(f"\nReading: {pdf_path.name}")

        reader = PdfReader(pdf_path)

        extracted_text = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                extracted_text += text + "\n"

        if not extracted_text.strip():
            print(f"No readable text in {pdf_path.name}")
            continue

        # Divide this PDF into smaller chunks
        start = 0

        while start < len(extracted_text):

            end = start + chunk_size

            chunk = extracted_text[start:end]

            all_chunks.append(chunk)

            start += chunk_size - overlap

        print(f"Processed: {pdf_path.name}")

    print(f"\nTotal chunks created: {len(all_chunks)}")

    return all_chunks
