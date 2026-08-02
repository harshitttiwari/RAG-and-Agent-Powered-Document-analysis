# agent_tools.py
from langchain_community.tools import DuckDuckGoSearchRun
from llm_config import llm

def run_agent(query: str, document_tool):
    """Router using Gemini function calling with web search synthesis."""
    web_tool = DuckDuckGoSearchRun()
    tools = [document_tool, web_tool]
    
    response = llm.bind_tools(tools).invoke(query)
    
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        if "duck" in tool_name.lower():
            # Use query from tool call args if available to strip conversational prefixes like 'okay tell about'
            search_args = tool_call.get("args", {})
            search_query = search_args.get("query", search_args.get("__arg1", query)) if isinstance(search_args, dict) else query
            
            raw_search = web_tool.run(search_query)
            
            # Synthesize web search context with LLM knowledge for a complete, professional answer
            synthesis_prompt = (
                f"Answer the user's question: '{query}' clearly, comprehensively, and professionally.\n"
                f"Use the following web search context if helpful:\n{raw_search}"
            )
            synthesized_answer = llm.invoke(synthesis_prompt).content.strip()
            return {"output": synthesized_answer, "intermediate_steps": [(web_tool, raw_search)]}
            
    output = document_tool.run(query)
    return {"output": output, "intermediate_steps": [(document_tool, output)]}


