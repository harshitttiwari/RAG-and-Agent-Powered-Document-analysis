#app.py
import argparse 
import os
from langchain_core.tools import Tool
from pdf_loader import load_and_split_pdf
from cache_handler import is_cache_valid, save_cache_metadata, clear_db_and_cache_metadata
from vectordb import create_vectordb_from_docs, load_existing_vectordb
from qa_chain import get_qa_chain
from agent_tools import run_agent
from auto_questioner import generate_follow_up, resolve_follow_up
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
API_KEY = os.getenv("GROQ_API_KEY")

def main():
    parser = argparse.ArgumentParser(description="Professional Document Q&A App with Router Agent")
    parser.add_argument("--pdf", type=str, default="laws.pdf", help="Path to the PDF file to load.")
    parser.add_argument("--rebuild", action="store_true", help="Force a full rebuild of the database.")
    args = parser.parse_args()

    if not API_KEY:
        print(" Error: GROQ_API_KEY not found in .env file.")
        return
    
    docs = load_and_split_pdf(args.pdf, CHUNK_SIZE, CHUNK_OVERLAP)
    if docs is None:
        return

    if args.rebuild:
        clear_db_and_cache_metadata()

    if is_cache_valid(args.pdf, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL):
        vectordb = load_existing_vectordb(EMBEDDING_MODEL)
    else:
        print(" Cache miss or rebuild forced: Rebuilding database from scratch...")
        clear_db_and_cache_metadata()
        vectordb = create_vectordb_from_docs(docs, EMBEDDING_MODEL)
        save_cache_metadata(args.pdf, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL)

    qa_chain = get_qa_chain(vectordb, docs=docs)

    def run_qa_and_print_sources(query: str) -> str:
        response = qa_chain.invoke({"question": query})
        answer = response.get("answer", response.get("result", "No answer found."))
        source_docs = response.get("source_documents", [])
        if source_docs:
            print("\n--- Sources from Document ---")
            for i, doc in enumerate(source_docs):
                source_preview = doc.page_content[:200].replace("\n", " ") + "..."
                page = doc.metadata.get('page', 'N/A')
                section = doc.metadata.get('section', '')
                sec_label = f" ({section})" if section else ""
                print(f"[{i+1}] Page {page}{sec_label}: {source_preview}")
            print("---------------------------")
        return answer
    
    # document_tool = Tool(
    #     name="Document QA System",
    #     func=run_qa_and_print_sources,
    #     description=f"""
    #     Use this tool as your primary and preferred source for answering questions about the provided document: '{args.pdf}'.
    #     This document contains the Supreme Court syllabus and opinion on the Google v. Oracle case,
    #     making it an authoritative source for topics like the Java SE API, copyright law, and the 'fair use' doctrine.
    #     """
    # )

    document_tool = Tool(
    name="Document_QA_System",
    func=run_qa_and_print_sources,
    # TAdv Des Work in All Scenarios   
    description=f"""
    This is your primary and most authoritative tool for answering questions about the document named '{os.path.basename(args.pdf)}'.
    You MUST prefer this tool over any other for questions that are directly about the content, people, events, or data within the document.
    If a question seems general but is related to the document's main subject matter, use this tool first to provide a specific, contextualized answer before attempting a general web search.
    """
    )

    print("\n System ready. Ask any question about the document or the web.")
    last_follow_up_question = None

    while True:
        try:
            user_question = input("\n  Your Question (or type 'exit'):\n> ")
            if user_question.lower() == "exit":
                break
            
            question_to_process = user_question
            
            if last_follow_up_question:
                intent, resolved_question = resolve_follow_up(user_question, last_follow_up_question)
                if intent == "answer_to_follow_up":
                    question_to_process = resolved_question
                    print(f"\n Follow-Up Question:'{question_to_process}'")

            response_dict = run_agent(question_to_process, document_tool)
            agent_answer = response_dict.get("output", "No answer found.").strip()
            
            print("\n Agent Answer:\n", agent_answer)
            
            intermediate_steps = response_dict.get("intermediate_steps", [])
            
            last_tool = intermediate_steps[-1][0] if intermediate_steps else None
            last_tool_name = getattr(last_tool, "name", getattr(last_tool, "tool", "")) if last_tool else ""
            if last_tool_name == "Document_QA_System":
                follow_up = generate_follow_up(agent_answer, question_to_process)
                print("\n Follow-Up Question:\n", follow_up)
                last_follow_up_question = follow_up
            else:
                last_follow_up_question = None

        except KeyboardInterrupt:
             print("\n Exiting due to user interruption. Bye.")
             break
        except Exception as e:
            print(f"An error occurred during agent execution: {e}")
            last_follow_up_question = None

if __name__ == "__main__":
    main()

