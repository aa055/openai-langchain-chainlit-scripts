from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper

import chainlit as cl

#####################
# Create ArxivAPIWrapper with custom parameters
arxiv_wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=4000)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)


@cl.on_chat_start
def start():
    llm = ChatOpenAI(
        model="gpt-4.1",
        temperature=0.3,
        max_completion_tokens=256,
        streaming=True, 
    )
    tools = [
        arxiv_tool
    ]

    agent_chain = create_agent(
        model=llm,
        tools=tools,
    )

    cl.user_session.set("agent", agent_chain)


# @cl.on_message
# async def main(message):
#     agent = cl.user_session.get("agent") 

#     # Use invoke with the new message format
#     response = await cl.make_async(agent.invoke)(
#         {"messages": [{"role": "user", "content": message.content}]}
#     )
    
#     # Extract and send the final response
#     final_message = response["messages"][-1].content
#     await cl.Message(content=final_message).send()


## Enable streaming
@cl.on_message
async def main(message):
    agent = cl.user_session.get("agent") 
    
    msg = cl.Message(content="")

    # Stream events from the agent
    async for event in agent.astream_events(
        {"messages": [{"role": "user", "content": message.content}]},
        version="v1"
    ):
        kind = event["event"]
        
        # Stream LLM tokens
        if kind == "on_chat_model_stream":
            content = event["data"]["chunk"].content
            if content:
                await msg.stream_token(content)
    
    await msg.send()

