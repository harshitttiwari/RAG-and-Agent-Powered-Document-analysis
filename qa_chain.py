# qa_chain.py
from langchain.chains import RetrievalQA 
from langchain.retrievers.multi_query import MultiQueryRetriever
from llm_config import llm
import logging 

logging.basicConfig() # 
logging.getLogger("langchain.retrieval.multi_query").setLevel(logging.INFO) 

def get_qa_chain(vectordb, k=12, chain_type="stuff"): 
    """
    Creates a advanced QA chain using a tuned MultiQueryRetriever.
    """
    # Create MultiQueryRetriever
    retriever_from_llm = MultiQueryRetriever.from_llm(
        retriever=vectordb.as_retriever(search_kwargs={'k': k}),
        llm=llm
    )

    # Use the new, more powerful retriever in the QA chain
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type=chain_type,
        retriever=retriever_from_llm,
        return_source_documents=True
    )
