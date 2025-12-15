from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_community.tools import ShellTool

import chainlit as cl


shell_tool = ShellTool()


@cl.on_chat_start
def start():
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        streaming=True
    )

    shell_tool.description = shell_tool.description + f"args {shell_tool.args}".replace(
        "{", "{{"
    ).replace("}", "}}")

    agent = create_agent(
        model=llm,
        tools=[shell_tool],
    )
    
    cl.user_session.set("agent", agent)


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