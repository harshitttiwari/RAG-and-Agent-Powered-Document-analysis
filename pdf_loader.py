# pdf_loader.py
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 100

def _detect_section(text: str, current_section: str) -> str:
    """Detects legal opinion section from page header text."""
    head = text[:250].lower()
    if "dissenting" in head:
        return "Dissent"
    if "appendixes" in head or "appendix to opinion" in head:
        return "Appendix"
    if "syllabus" in head:
        return "Syllabus"
    if "opinion of the court" in head:
        return "Majority Opinion"
    return current_section


def load_and_split_pdf(path: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """
    Loads a PDF as Markdown, tags 1-indexed page & section metadata, and splits into chunks.
    Handles cases where the file is not found.
    """
    try:
        print(f" Loading and splitting PDF from: {path}")
        loader = PyMuPDF4LLMLoader(path)
        docs = loader.load()

        current_section = "Document"
        for doc in docs:
            raw_page = doc.metadata.get("page")
            if isinstance(raw_page, int):
                doc.metadata["page"] = raw_page + 1
            current_section = _detect_section(doc.page_content, current_section)
            doc.metadata["section"] = current_section

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        split_docs = splitter.split_documents(docs)
        print(f" PDF split into {len(split_docs)} chunks.")
        return split_docs
        
    except (FileNotFoundError, ValueError) as e:
        # This catches errors when the file path is invalid or missing.
        print(f"Error: The file path '{path}' is not valid or the file could not be accessed.") 
        print(f"   (Underlying error: {e})") 
        return None
        
    except Exception as e:
        # A general catch-all for other unexpected errors.
        print(f"An unexpected error occurred: {e}")
        return None