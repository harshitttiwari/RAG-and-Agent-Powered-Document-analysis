# agent_tools.py
from ddgs import DDGS
from langchain.tools import tool
from llm_config import llm


@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo for current events or general knowledge outside the document."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No web search results found."
        return "\n".join(
            f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})"
            for r in results
        )
    except Exception as e:
        return f"Web search failed: {e}"


def run_agent(query: str, document_tool):
    """Router using function calling with strict document-first routing."""
    tools = [document_tool, web_search]
    router_messages = [
        (
            "system",
            f"You are a routing assistant. You have two tools:\n"
            f"1. `{document_tool.name}`: {document_tool.description}\n"
            f"2. `{web_search.name}`: Use ONLY for real-time/current events, weather, news, or topics completely unrelated to the document.\n\n"
            "For any question about legal holdings, statutes, opinions, justices, parties, code, numbers, or concepts that could be in the document, "
            f"ALWAYS choose `{document_tool.name}`."
        ),
        ("human", query),
    ]

    response = llm.bind_tools(tools).invoke(router_messages)

    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        if tool_name == web_search.name:
            search_args = tool_call.get("args", {})
            search_query = (
                search_args.get("query", query)
                if isinstance(search_args, dict)
                else query
            )

            raw_search = web_search.invoke(search_query)

            synthesis_prompt = (
                f"Answer the user's question: '{query}' clearly, comprehensively, and professionally.\n"
                f"Use the following web search context if helpful:\n{raw_search}"
            )
            synthesized_answer = llm.invoke(synthesis_prompt).content.strip()
            return {"output": synthesized_answer, "intermediate_steps": [(web_search, raw_search)]}

    output = document_tool.run(query)
    return {"output": output, "intermediate_steps": [(document_tool, output)]}


