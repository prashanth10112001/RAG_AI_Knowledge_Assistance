from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class ParsedDocument:
    filename: str

    total_pages: int

    pages: list[dict]


class DocumentParser:
    SUPPORTED_EXTENSIONS = {".pdf"}

    def parse(self, file_path: str | Path) -> ParsedDocument:

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = file_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")

        return self.parse_pdf(file_path)

    def parse_pdf(self, file_path: Path) -> ParsedDocument:

        pages = []

        with pymupdf.open(file_path) as document:
            if document.needs_pass:
                raise ValueError("Password-protected PDFs are not supported")

            total_pages = len(document)

            for page_number, page in enumerate(document, start=1):
                text = page.get_text().strip()

                if not text:
                    continue

                pages.append(
                    {"filename": file_path.name, "page": page_number, "text": text}
                )

        if not pages:
            raise ValueError("No extractable text found in the document")

        return ParsedDocument(
            filename=file_path.name, total_pages=total_pages, pages=pages
        )
