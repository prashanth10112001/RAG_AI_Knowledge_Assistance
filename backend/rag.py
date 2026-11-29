from pathlib import Path
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_text(file_path):
    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()

            if text:
                pages.append(
                    {
                        "filename": Path(file_path).name,
                        "page": page_number,
                        "text": text,
                    }
                )

    if not pages:
        raise ValueError("No extractable text found in PDF")

    return pages


def chunk_documents(pages, chunk_size=800, chunk_overlap=100):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])

        for index, text in enumerate(page_chunks):
            chunks.append(
                {
                    "filename": page["filename"],
                    "page": page["page"],
                    "chunk_index": index,
                    "text": text,
                }
            )

    return chunks


if __name__ == "__main__":
    file_path = Path(__file__).parent / "data" / "sample.pdf"

    pages = extract_text(file_path)
    chunks = chunk_documents(pages)

    print("Total extracted pages:", len(pages))
    print("Total chunks:", len(chunks))

    for chunk in chunks[:3]:
        print("\nFilename:", chunk["filename"])
        print("Page:", chunk["page"])
        print("Chunk index:", chunk["chunk_index"])
        print("Chunk length:", len(chunk["text"]))
        print("Text:", chunk["text"])
