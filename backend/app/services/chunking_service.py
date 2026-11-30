from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


class ChunkingService:
    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "Chunk overlap must be non-negative and less than chunk size"
            )

        self.chunk_size = chunk_size

        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )

    def chunk_documents(self, pages: list[dict]) -> list[dict]:

        if not pages:
            raise ValueError("Cannot chunk an empty page list")

        chunks = []

        for page in pages:
            page_chunks = self.splitter.split_text(page["text"])

            for chunk_index, chunk_text in enumerate(page_chunks):
                chunks.append(
                    {
                        "filename": page["filename"],
                        "page": page["page"],
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                    }
                )

        if not chunks:
            raise ValueError("No chunks generated")

        return chunks
