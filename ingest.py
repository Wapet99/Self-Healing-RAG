import os
from pathlib import Path # mac/windows agnostic filepath handling
from langchain_community.document_loaders import TextLoader # loads .txt files
from langchain_text_splitters import RecursiveCharacterTextSplitter # breaks text into chunks
import chromadb # vector database client
from dotenv import load_dotenv

## load environment variables
load_dotenv()

## initialise ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db") # saves data to persistent folder, only need to run ingestion once.

collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"} # cosine similarity good for shared meaning in text
) # if collection exists, opens it, otherwise creates it

## load and split documents
def load_and_split_docs(docs_folder: str) -> list:
    """Load all .txt files from a folder and split into chunks."""
    all_chunks=[]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, # each piece of text at most 300 characters
        chunk_overlap=50, # each chunk shares 50 characters with prior to prevent truncating sentences and losing context to understand it
        length_function=len
    ) # RCTS tries to split on natural boundaries (paragraph, sentences, then words), only if none produce small enough chunk does it split mid-sentence
    # This keeps more meaningful information together

    docs_path = Path(docs_folder)
    for txt_file in docs_path.glob("*.txt"):
        loader = TextLoader(str(txt_file), encoding="utf-8")
        documents = loader.load()
        chunks = text_splitter.split_documents(documents)
        all_chunks.extend(chunks)
        print(f"Loaded {len(chunks)} chunks from {txt_file.name}")

    return all_chunks
    
## store chunks in chromaDB
def ingest_to_chromadb(chunks: list) -> None:
    """Store document chunks in ChromaDB."""
    documents = [chunk.page_content for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": chunk.metadata.get("source", "unknown")}
        for chunk in chunks
    ]

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )
    print(f"Stored {len(documents)} chunks in ChromaDB")
    # ChromaDB automatically converts text into embeddings using built-in SentenceTransformer model, no external embedding API call

## main run
if __name__ == "__main__":
    print("Starting document ingestion...")
    chunks = load_and_split_docs("docs")

    if not chunks:
        print("No .txt files found in docs/ folder")
    else:
        ingest_to_chromadb(chunks)
        print(f"\nFinished! Total chunks stored: {len(chunks)}")
        print("Knowledge base ready.")