from langchain_community.tools import ShellTool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
import os

### NOTE: Careful when using ShellTool as it can execute arbitrary commands on your system.
### Make sure to understand the security implications and possibly restrict its usage.

# Initialize ShellTool with safety settings
shell_tool = ShellTool(
    ask_human_input=False 
)

llm = ChatOpenAI(
    model="gpt-4.1",
    temperature=0,
    max_completion_tokens=256
)

# Enhance tool description for the agent to understand it's a Windows shell
shell_tool.description = (
    shell_tool.description + 
    f"\nargs {shell_tool.args}. "
    "Use this tool to execute shell commands on Windows. "
    "Common commands: dir (list files), cd (change directory), "
    "type (read file), echo (print text), mkdir (create folder). "
    "For file operations, use proper Windows syntax."
).replace("{", "{{").replace("}", "}}")


agent = create_agent(
    model=llm,
    tools=[shell_tool],
)

# Example usage
if __name__ == "__main__":
    # Example 1: Create a Python file with hello world
    print("=== Example 1: Create Python file ===")
    response1 = agent.invoke(
        {"messages": [{"role": "user", "content": "Create a Python file called hello.py that prints 'Hello World'"}]}
    )
    print(response1["messages"][-1].content)
    print("\n")
    
    # Example 2: List current directory
    print("=== Example 2: List directory ===")
    response2 = agent.invoke(
        {"messages": [{"role": "user", "content": "List all files in the current directory"}]}
    )
    print(response2["messages"][-1].content)
    print("\n")
    
    # Example 3: Create and organize folders
    print("=== Example 3: Create folder structure ===")
    response3 = agent.invoke(
        {"messages": [{"role": "user", "content": "Create a folder called 'test_project' with subfolders 'src' and 'data'"}]}
    )
    print(response3["messages"][-1].content)



## Other useful commands:

# # execute multiple commands in sequence
# response = agent.invoke({
#     "messages": [{
#         "role": "user", 
#         "content": """
#         1. Create a folder called 'backup'
#         2. Copy all .txt files to the backup folder
#         3. List the contents of the backup folder
#         """
#     }]
# })
