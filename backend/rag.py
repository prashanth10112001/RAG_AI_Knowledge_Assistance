from pathlib import Path
import pymupdf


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


if __name__ == "__main__":
    file_path = Path(__file__).parent / "data" / "sample.pdf"

    pages = extract_text(file_path)

    print("Total extracted pages:", len(pages))

    for page in pages[:2]:
        print(f"\nFilename: {page['filename']}")
        print(f"Page: {page['page']}")
        print(f"Text: {page['text'][:500]}")
