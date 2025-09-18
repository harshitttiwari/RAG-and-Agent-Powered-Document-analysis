# llm_config.py
from langchain_google_genai import ChatGoogleGenerativeAI
from config import API_KEY

llm = ChatGoogleGenerativeAI(
    # model="gemini-2.0-flash-lite",
    model="gemini-2.5-flash", # wE CAN CHANGE ACC TO OUR NEED 
    temperature=0.1,
    google_api_key=API_KEY
)

# llm = ChatGroq(
#                 model="openai/gpt-oss-120b",
#                 # model="openai/gpt-oss-20b",
#                 groq_api_key=GROQ_API_KEY,
#                 temperature=0.1)

