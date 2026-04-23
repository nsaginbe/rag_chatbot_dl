"""
Document loaders for PDF, DOCX, HTML, TXT, and Markdown files.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    BSHTMLLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from llama_index.core import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}


def _load_file(file_path: str) -> List[Document]:
    
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        lc_docs = PyPDFLoader(file_path, mode="single").load()
    elif ext == ".docx":
        lc_docs = Docx2txtLoader(file_path).load()
    elif ext in {".html", ".htm"}:
        lc_docs = BSHTMLLoader(file_path, open_encoding="utf-8").load()
    elif ext == ".txt":
        lc_docs = TextLoader(file_path, encoding="utf-8").load()
    elif ext == ".md":
        lc_docs = UnstructuredMarkdownLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    documents = []
    for lc_doc in lc_docs:
        metadata = {
            "source": path.name,
            "title": lc_doc.metadata.get("title") or path.stem,
            "date": (
                lc_doc.metadata.get("creationdate")
                or lc_doc.metadata.get("date")
                or ""
            ),
            "file_path": str(path.resolve()),
        }
        documents.append(Document(text=lc_doc.page_content, metadata=metadata))

    return documents


def load_documents(data_dir: str) -> List[Document]:

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents = []
    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        print(f"  Loading: {file_path.name}")
        file_docs = _load_file(str(file_path))
        documents.extend(file_docs)
        print(f"    → {len(file_docs)} document(s) loaded")

    if not documents:
        raise ValueError(
            f"No supported documents found in '{data_dir}'. "
            f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    print(f"\nTotal documents loaded: {len(documents)}")
    return documents
