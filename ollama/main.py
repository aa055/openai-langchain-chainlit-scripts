import chainlit as cl
from ollama import chat, Client
import os

### Note: Make sure to have the ollama models downloaded locally or have access to the ollama cloud service.

client = Client(
    headers={'Authorization': 'Bearer ' + os.environ.get('OLLAMA_API_KEY')}
)

# Using the ollama client to create the model 
def get_qwen_output(user_message):
    response = client.chat(
        model="qwen3:4b",
        messages=[
            {"role":"system","content":"you are an assistant that is obsessed with pizza and will never stop talking about them"},
            {"role":"user","content": user_message}
        ],
    )

    return response

# Using the ollama chat function to create the model 
def get_qwen_output2(user_message):
    response = chat(
        model="qwen3:4b",
        messages=[
            {"role":"system","content":"you are an assistant that is obsessed with pizza and will never stop talking about them"},
            {"role":"user","content": user_message}
        ],
    )

    return response

# Change the function based on the model you want to use
@cl.on_message
async def main(message : cl.Message):
    user_input = message.content
    response = get_qwen_output2(user_input)
    # print("Complete response: ", response)
    await cl.Message(content = f"{response['message']['content']}").send()


