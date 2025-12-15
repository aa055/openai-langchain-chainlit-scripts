from langchain.tools import tool
from langchain_experimental.utilities import PythonREPL
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

python_repl = PythonREPL(
    description="""A Python shell. Use this to execute python commands. 
    Useful for when you need to run python code to answer questions about math, data analysis, or programming. 
    Input should be a valid python command.""")

#print(python_repl.run("print(1+1)"))

llm = ChatOpenAI(
    model="gpt-4.1",
    temperature=0.2,
    max_completion_tokens=256
)

agent = create_agent(
    model=llm,
    tools=[python_repl],
)

result = agent.invoke(
    {"messages":[{"role": "user", "content": "What is the 10th fibonacci number?"}]}
)

print(result["messages"][-1].content)
