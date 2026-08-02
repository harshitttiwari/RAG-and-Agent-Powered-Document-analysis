# llm_config.py
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    google_api_key=API_KEY
)

# llm = ChatGroq(
#         model="openai/gpt-oss-120b",
#        # model="openai/gpt-oss-20b",
#         groq_api_key=GROQ_API_KEY,
#          temperature=0.1)

