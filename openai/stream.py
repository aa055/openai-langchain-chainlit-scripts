from langchain.agents import create_agent
from langchain_community.tools import ShellTool

shell_tool = ShellTool()

tools = [shell_tool]
agent = create_agent("gpt-4.1", tools)

input_message = {
    "role": "user",
    "content": (
        "Download the README here and identify the link for LangChain tutorials: "
        "https://raw.githubusercontent.com/langchain-ai/langchain/master/README.md"
    ),
}

for step in agent.stream(
    {"messages": [input_message]},
        stream_mode="values",
):
    step["messages"][-1].pretty_print()