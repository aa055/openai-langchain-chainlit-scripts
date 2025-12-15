import chainlit as cl


@cl.on_chat_start # this function is called everytime chat is opened or started
async def on_chat_start():
    await cl.Message(content="Hello, World!").send()

@cl.on_message # this function will be called every time a user inputs a message in the UI
async def on_message(message: cl.Message):
    await cl.Message(content=f"You said: {message.content}").send()


