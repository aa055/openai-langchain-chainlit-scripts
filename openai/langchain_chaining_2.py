from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Define the prompt template
prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic}"
)

# 2. Define the model
llm = ChatOpenAI(model="gpt-4.1", temperature=0.2, max_tokens=128)

# 3. Instantiate the parser
output_parser = StrOutputParser()

# 4. Build the chain
# The pipe operator chains the prompt -> model -> parser
chain = prompt | llm | output_parser

# 5. Invoke the chain
result = chain.invoke({"topic": "chickens"})
print(result)