import chainlit as cl
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
# from langchain.chains import LLMChain
import os

# os.environ.get("OPENAI_API_KEY")

llm = ChatOpenAI(name='gpt-4.1', temperature=0.2, streaming=True)


# PromptTemplate is for single, plain-text prompts
template = """Question: {question}
Answer: Let's think step by step."""
prompt = PromptTemplate(template=template, input_variables=["question"])

# using chat prompt template
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful assistant that thinks step by step to answer the question."),
#     ("user", "{question}")
# ])

@cl.on_chat_start
def main():
    llm_chain = prompt | llm
    cl.user_session.set("llm_chain", llm_chain)

@cl.on_message
async def main(message : str):
    llm_chain = cl.user_session.get("llm_chain")

    res = llm_chain.invoke({"question": message.content})

    print(res)

    await cl.Message(content=res).send()




