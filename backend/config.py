
import os
from google import genai
from dotenv import load_dotenv
from pathlib import Path

# Load API key from backend/.env
load_dotenv(Path(__file__).resolve().parent / ".env")

# Gemini model settings
MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"


def create_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    client = genai.Client(api_key=api_key)
    return client
