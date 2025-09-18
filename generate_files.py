import os
# Use current working directory
folder = os.getcwd()

files_content = {
    "app.py": '''from qa_chain import run_qa_chain

if __name__ == "__main__":
    query = input("Ask a question about the document: ")
    result = run_qa_chain(query)
    print("Answer:", result)
''',

    "config.py": '''# Store Gemini or other API keys and constants here
GEMINI_API_KEY = "your_gemini_api_key_here"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
''',

    "llm_config.py": '''from langchain.llms import OpenAI
from config import GEMINI_API_KEY

def load_llm():
    return OpenAI(openai_api_key=GEMINI_API_KEY)
''',

    "vectordb.py": '''from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
import os

def get_vectorstore():
    persist_directory = "db"
    embedding = OpenAIEmbeddings()
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
    return vectordb
''',

    "pdf_loader.py": '''from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP

def load_and_split_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documents)
''',

    "qa_chain.py": '''from langchain.chains import RetrievalQA
from llm_config import load_llm
from vectordb import get_vectorstore

def run_qa_chain(question):
    llm = load_llm()
    vectordb = get_vectorstore()
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectordb.as_retriever())
    return qa.run(question)
''',

    "auto_questioner.py": '''# This file generates follow-up or argument-style questions (dummy for now)

def generate_follow_up(question):
    return f"What do you mean by: {question}?"

def generate_argument_style(question):
    return f"Can you defend this idea: {question}?"
''',

    "agent_tools.py": '''# This file is for adding tools like SerpAPI or Tavily search
# Example: dummy tool function

def web_search(query):
    return f"Simulated web search result for '{query}'"
''',

    "requirements.txt": '''langchain
pypdf
chromadb
openai
google-search-results
tavily-python
python-dotenv
'''
}

# Write all files in the current directory
for filename, content in files_content.items():
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

print("✅ All files generated successfully in:", folder)


