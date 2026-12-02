# llm_config.py
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = init_chat_model(
    "groq:openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_retries=2,
    timeout=60,
)

fast_llm = init_chat_model(
    "groq:openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_retries=2,
    timeout=60,
)


