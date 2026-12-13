import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

DATASET_PATH = BASE_DIR / "data" / "college_faq.csv"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 3

SIMILARITY_THRESHOLD = 0.35

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

REFUSAL_MESSAGE = (
    "I could not find this information in the provided dataset."
)