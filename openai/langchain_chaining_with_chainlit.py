import chainlit as cl
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
import os

os.environ.get("OPENAI_API_KEY")

# 1. Define the prompt
# prompt = ChatPromptTemplate.from_messages("""Question: {question}
# Answer: Let's think step by step."""
# )

template = """Question: {question}
Answer: Let's think step by step."""

prompt = PromptTemplate(template=template, input_variables = ["question"])


# Correct constructor
model = ChatOpenAI(
    model="gpt-4.1",
    temperature=0,
    max_tokens=256,
    streaming=True,
)

@cl.on_chat_start
def setup():
    # Create the chain (runnable pipeline)
    chain = prompt | model
    cl.user_session.set("llm_chain", chain)

@cl.on_message
async def handle_message(message: cl.Message):
    chain = cl.user_session.get("llm_chain")

    # Create an empty message to stream into
    msg = cl.Message(content="")
    await msg.send()

    # Stream tokens without callbacks
    async for chunk in chain.astream({"question": message.content}):
        if hasattr(chunk, "content") and chunk.content:
            msg.content += chunk.content
            await msg.update()

    # Done — streamed fully
