import chainlit as cl
import openai
from openai import OpenAI
import os

## run this in powershell: $env:OPENAI_API_KEY="your_openai_api_key_here"
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

# If using the openai model - make sure to define the "OPENAI_API_KEY" in the env => 
def get_gpt_output(user_message):
    response = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role":"system","content":"You are an assistant that is an expert on general knowledge"},
            {"role":"user","content": user_message}
        ],
        temperature=0.2,
        max_output_tokens=256,
        # top_p=1,
    )

    return response

@cl.on_message
async def main(message : cl.Message):
    input_message = message.content
    await cl.Message(content = f"{get_gpt_output(input_message).output_text}",).send()

