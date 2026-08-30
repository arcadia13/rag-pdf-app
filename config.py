import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

# application base_url
BASE_URL: Path = Path(__file__).parent.resolve()
DATA_DIR: Path = BASE_URL / "data"
STATIC_DIR: Path = BASE_URL / "static"
PERSIST_DIR: Path = DATA_DIR / "chroma_db"

load_dotenv()
API_KEY = os.getenv("API_KEY")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gemma4:latest")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")


if not API_KEY:
    raise ValueError("API_KEY is not set in the environment variables.")

if not OLLAMA_BASE_URL:
    raise ValueError("OLLAMA_BASE_URL is not set in the environment variables.")

if not OLLAMA_CHAT_MODEL:
    raise ValueError("OLLAMA_CHAT_MODEL is not set in the environment variables.")

if not OLLAMA_EMBEDDING_MODEL:
    raise ValueError("OLLAMA_EMBEDDING_MODEL is not set in the environment variables.")

print("Complete load configuration.")
