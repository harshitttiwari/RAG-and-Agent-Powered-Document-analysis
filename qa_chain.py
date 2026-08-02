# qa_chain.py
from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_config import llm

def get_qa_chain(vectordb, k=12):
    """Conversational RAG Chain powered by official ConversationSummaryBufferMemory."""
    retriever = vectordb.as_retriever(search_kwargs={'k': k})
    memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=500)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI assistant analyzing documents.\nContext:\n{context}\nChat History:\n{history}"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm | StrOutputParser()

    class ConversationalRAGChain:
        def invoke(self, input_data) -> dict:
            query = input_data.get("question", input_data.get("query", "")) if isinstance(input_data, dict) else str(input_data)
            
            docs = retriever.invoke(query)
            context = "\n\n".join([d.page_content for d in docs])
            
            mem_vars = memory.load_memory_variables({})
            history_str = mem_vars.get("history", "")
            
            answer = chain.invoke({
                "context": context,
                "history": history_str,
                "question": query
            })
            
            memory.save_context({"input": query}, {"output": answer})
            return {"result": answer, "answer": answer, "source_documents": docs}

    return ConversationalRAGChain()







