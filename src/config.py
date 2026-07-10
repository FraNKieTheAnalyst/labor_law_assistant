"""Configuration centralisée du projet."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Charger le .env
BASE_DIR = Path(__file__).resolve().parent.parent
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# === Chemins ===
DATA_DIR = BASE_DIR / "data"
CORPUS_FILE = DATA_DIR / "code_travail" / "code_travail_articles_complet.json"
CHROMA_DIR = DATA_DIR / "chroma_db"  # Base vectorielle persistée

# === Embedding ===
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# === LLM (Groq) ===
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# === RAG ===
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "5"))  # Nombre de chunks retournés
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))

# === Disclaimer ===
DISCLAIMER = (
    "\n\n⚠️ **Avertissement** : Cet assistant ne fournit pas de conseil juridique. "
    "Consultez un avocat ou l'inspection du travail pour votre situation personnelle."
)