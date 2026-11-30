import sys

from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.services.document_parser import DocumentParser

from legacy.rag import extract_text


PDF_PATH = ROOT_DIR / "backend" / "data" / "sample.pdf"


def test_parsing():

    print("\n1. PDF parsing")

    parser = DocumentParser()

    parsed = parser.parse(PDF_PATH)

    print("Filename:", parsed.filename)

    print("Total pages:", parsed.total_pages)

    print("Extracted pages:", len(parsed.pages))

    assert parsed.filename == "sample.pdf"

    assert parsed.total_pages == 11

    assert len(parsed.pages) == 11

    print("PDF parsing: PASSED")


def test_parsing_parity():

    print("\n2. Original parser parity")

    parser = DocumentParser()

    original_pages = extract_text(PDF_PATH)

    parsed = parser.parse(PDF_PATH)

    assert len(original_pages) == len(parsed.pages)

    for old, new in zip(original_pages, parsed.pages):
        assert old["filename"] == new["filename"]

        assert old["page"] == new["page"]

        assert old["text"] == new["text"], f"Text mismatch on page {new['page']}"

        print(f"Page {new['page']}: {len(new['text'])} characters | MATCH")

    total_characters = sum(len(page["text"]) for page in parsed.pages)

    print("Total extracted characters:", total_characters)

    print("Original parser parity: PASSED")


def test_missing_file():

    print("\n3. Missing file validation")

    parser = DocumentParser()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "missing.pdf"

        try:
            parser.parse(path)

        except FileNotFoundError:
            print("Missing file rejected")

        else:
            raise AssertionError("Missing file was accepted")

    print("Missing file validation: PASSED")


def test_unsupported_format():

    print("\n4. Unsupported format validation")

    parser = DocumentParser()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "test.xyz"

        path.write_text("Test document", encoding="utf-8")

        try:
            parser.parse(path)

        except ValueError as error:
            assert "Unsupported file type" in str(error)

            print("Rejected:", error)

        else:
            raise AssertionError("Unsupported format was accepted")

    print("Unsupported format validation: PASSED")


def test_empty_pdf():

    print("\n5. Empty PDF validation")

    parser = DocumentParser()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "empty.pdf"

        with pymupdf.open() as document:
            document.new_page()

            document.save(path)

        try:
            parser.parse(path)

        except ValueError as error:
            assert "No extractable text" in str(error)

            print("Rejected:", error)

        else:
            raise AssertionError("Empty PDF was accepted")

    print("Empty PDF validation: PASSED")


def test_blank_page_preservation():

    print("\n6. Blank page preservation")

    parser = DocumentParser()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "blank_page_test.pdf"

        with pymupdf.open() as document:
            page = document.new_page()

            page.insert_text((72, 72), "First page contains text.")

            # Second page intentionally blank.
            document.new_page()

            page = document.new_page()

            page.insert_text((72, 72), "Third page contains text.")

            document.save(path)

        parsed = parser.parse(path)

        page_numbers = [page["page"] for page in parsed.pages]

        print("Physical pages:", parsed.total_pages)

        print("Extracted pages:", len(parsed.pages))

        print("Original page numbers:", page_numbers)

        assert parsed.total_pages == 3

        assert len(parsed.pages) == 2

        assert page_numbers == [1, 3]

    print("Blank page preservation: PASSED")


if __name__ == "__main__":
    test_parsing()

    test_parsing_parity()

    test_missing_file()

    test_unsupported_format()

    test_empty_pdf()

    test_blank_page_preservation()

    print("\n" + "=" * 60)

    print("ALL DOCUMENT PARSER TESTS PASSED")
