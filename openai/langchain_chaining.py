from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import os

# os.environ.get("OPENAI_API_KEY")

# 1. Define the components
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates English to French."),
    ("user", "{input}")
])

print("Prompt: ", prompt)

# Works as well:
# from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate
# prompt = ChatPromptTemplate.from_messages([
#     SystemMessagePromptTemplate.from_template("You are a helpful assistant that translates English to French."),
#     HumanMessagePromptTemplate.from_template("{input}")
# ])

model = ChatOpenAI(
    name='gpt-4.1',
    temperature=0,
    streaming=True
)

# 2. Chain the components with the pipe operator
chain = prompt | model

# 3. Invoke the chain
response = chain.invoke({"input": "Hi, what is your name?"})

print(response.content)

