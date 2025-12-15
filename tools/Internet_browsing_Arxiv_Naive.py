from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper

#####################
# Create ArxivAPIWrapper with custom parameters
arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=4000)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

llm = ChatOpenAI(
    model="gpt-4.1",
    temperature=0.3,
    max_completion_tokens=256        
)

tools = [
    arxiv_tool
]

agent = create_agent(
    model=llm,
    tools=tools,
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is RLHF?"}]}
)

print(response["messages"][-1].content)