from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_community.tools import YouTubeSearchTool
import os

# Create the tool 
youtube_search_tool = YouTubeSearchTool()

@tool
def search_youtube(query: str) -> str:
    """Search for YouTube videos and return links.
    
    Args:
        query: The search query for YouTube videos
    Returns:
        A formatted list of YouTube video links: "https://www.youtube.com{video}"
    """
    results = youtube_search_tool.run(query)
    
    return results

tools = [
    search_youtube  # Use the custom tool instead
    # youtube_search_tool  # Or use this with the wrapper
]

chat_model = ChatOpenAI(
    model="gpt-4o",  # Note: "gpt-4.1" might not be valid, use "gpt-4o" or "gpt-4"
    temperature=0,
    max_completion_tokens=256
)

agent = create_agent(
    model=chat_model,
    tools=tools,
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "Search for video about a LangChain tutorial on YouTube."}]}
)
print(response["messages"][-1].content)