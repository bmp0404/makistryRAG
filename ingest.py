

import os
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma


load_dotenv()


DATA_PATH = "data/"
CHROMA_PATH = "chroma_db1"

def function_based_chunking(document):
    """
    Custom chunking function that handles document-specific chunking logic.
    First tries to chunk around natural document boundaries, then falls back to general chunking.
    """
    content = document.page_content
    metadata = document.metadata

    # Document-specific chunking (customize based on your document structure)
    document_chunks = []

    # Example: Split on sections, chapters, or other document markers
    # You can customize these patterns based on your document structure
    section_patterns = [
        r'\n\s*(?:Chapter|Section|Part)\s+\d+',  # Chapter/Section headers
        r'\n\s*\d+\.\s+[A-Z]',  # Numbered sections
        r'\n\s*[A-Z][A-Z\s]+\n',  # ALL CAPS headers
    ]

    for pattern in section_patterns:
        import re
        sections = re.split(pattern, content, flags=re.IGNORECASE)
        if len(sections) > 1:
            for i, section in enumerate(sections):
                if section.strip():
                    chunk_metadata = metadata.copy()
                    chunk_metadata['section_index'] = i
                    chunk_metadata['chunking_method'] = 'document_structure'

                    from langchain.schema import Document
                    document_chunks.append(Document(
                        page_content=section.strip(),
                        metadata=chunk_metadata
                    ))
            return document_chunks

    # If no document structure found, fall back to general recursive chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=400,
        length_function=len
    )

    general_chunks = text_splitter.split_documents([document])

    # Mark these as general chunks
    for chunk in general_chunks:
        chunk.metadata['chunking_method'] = 'recursive'

    return general_chunks

def main():
    """
    Main function to process documents, create embeddings, and store them in ChromaDB.
    """
    print("Starting ingestion process...")

    
    documents = []
    for filename in os.listdir(DATA_PATH):
        if filename.endswith('.pdf'):
            pdf_path = os.path.join(DATA_PATH, filename)
            try:
                loader = PyPDFLoader(pdf_path)
                documents.extend(loader.load())
                print(f"Loaded {filename}")
            except Exception as e:
                print(f"Failed to load {filename}: {e}")

    if not documents:
        print("No PDF documents found or loaded. Exiting.")
        return

    # Function-based chunking with document-aware splitting
    chunks = []

    for doc in documents:
        doc_chunks = function_based_chunking(doc)
        chunks.extend(doc_chunks)

    print(f"Split {len(documents)} documents into {len(chunks)} chunks using function-based approach.")

    embeddings = OpenAIEmbeddings()

    print("Creating new vector store... (This may take a while for large documents)")
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"Successfully created vector store with {db._collection.count()} vectors.")
    print("--- Ingestion Complete ---")


if __name__ == "__main__":
    main()