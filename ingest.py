from pathlib import Path
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"

def ingest():
    # Load all .txt files from the data directory
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()

    # Split documents into chunks for embedding
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    # Use local Ollama embeddings
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Store chunks in Chroma DB
    Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

if __name__ == "__main__":
    ingest()
