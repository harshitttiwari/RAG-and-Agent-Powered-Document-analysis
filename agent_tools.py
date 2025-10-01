# # agent_tools.py
from langchain.agents import initialize_agent, AgentType, Tool
from langchain_community.utilities import SerpAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun
from config import SERPAPI_KEY
from llm_config import llm

def get_web_search_tools():
    """Returns a list of tools for web searching."""
    tools = []
    if SERPAPI_KEY and SERPAPI_KEY != "hidden":
        serp = SerpAPIWrapper(serpapi_api_key=SERPAPI_KEY)
        tools.append(
            Tool(
                name="SerpAPI",
                func=serp.run,
                description="A premium web search engine. Use this for questions about current events, or recent information."
            )
        )
    tools.append(
        Tool(
            name="DuckDuckGo",
            func=DuckDuckGoSearchRun().run,
            description="A lightweight web search engine. Use this for simple web searches."
        )
    )
    return tools

def initialize_router_agent(document_tool: Tool):
    """
    Initializes the main router agent with a toolbox.
    """
    tools = [document_tool] + get_web_search_tools()

    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        # It tells the agent to return its steps.
        return_intermediate_steps=True,
        # Handle parsing errors gracefully
        handle_parsing_errors=True
     )
    print("\n✅ Router Agent initialized with the following tools:", [tool.name for tool in tools])
    return agent
