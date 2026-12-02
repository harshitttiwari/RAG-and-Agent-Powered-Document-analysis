# qa_chain.py
from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from llm_config import llm
from vectordb import HybridRerankRetriever


def get_qa_chain(vectordb, docs=None, k: int = 7):
    """Conversational RAG Chain with Hybrid + Rerank retrieval and core message history."""
    retriever = HybridRerankRetriever(vectordb, docs=docs, k=k)
    chat_history = []

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise legal and document analysis assistant. "
            "Answer the user's question strictly using ONLY the provided Context below. "
            "Each excerpt is labeled with `[Page X | Section]` (e.g., Majority Opinion, Dissent, Syllabus, Appendix). "
            "CRITICAL: NEVER attribute statements from a Dissent or Syllabus to 'The Court' or the majority holding—always check the Section label and clearly separate Majority Opinion vs. Dissent. "
            "Always cite the page number(s) (e.g., [Page 13]) when referencing facts. "
            "If the answer is not present in the provided Context, say: 'I could not find that information in the provided document.'\n\n"
            "Context:\n{context}"
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()

    class ConversationalRAGChain:
        def invoke(self, input_data) -> dict:
            query = input_data.get("question", input_data.get("query", "")) if isinstance(input_data, dict) else str(input_data)

            docs_found = retriever.invoke(query)
            context_parts = []
            for d in docs_found:
                page = d.metadata.get("page", "N/A")
                section = d.metadata.get("section", "Document")
                context_parts.append(f"[Page {page} | {section}]\n{d.page_content}")
            context = "\n\n".join(context_parts)

            trimmed_history = trim_messages(
                chat_history,
                max_tokens=10,
                token_counter=len,
                strategy="last",
                start_on="human",
                include_system=False,
            )

            answer = chain.invoke({
                "context": context,
                "history": trimmed_history,
                "question": query,
            })

            chat_history.extend([HumanMessage(content=query), AIMessage(content=answer)])
            return {"result": answer, "answer": answer, "source_documents": docs_found}

    return ConversationalRAGChain()







