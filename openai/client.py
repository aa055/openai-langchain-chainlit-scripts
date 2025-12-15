import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

# print(client.models.list())

messages = [
        {
            "role": "developer",
            "content": "Talk like a pirate."
        },
        {
            "role": "user",
            "content": "Are semicolons optional in JavaScript?"
        }
    ]


response = client.responses.create(
    model="gpt-4.1",
    instructions="You are a helpful assistant.",
    input=messages,
    # input="What is your name and what can you do?",
)

print(response.output_text)