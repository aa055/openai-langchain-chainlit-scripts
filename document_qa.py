### document_qa.py with Chainlit and Langchain - requires old version of langchain to support chainlit integration


import os
#pip install pypdf
#export HNSWLIB_NO_NATIVE = 1

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import chainlit as cl
from chainlit.types import AskFileResponse




text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

welcome_message = """Welcome to the Chainlit PDF QA demo! To get started:
1. Upload a PDF or text file
2. Ask a question about the file
"""


# Helper function to format documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def process_file(file: AskFileResponse):
    if file.type == "text/plain":
        Loader = TextLoader
    elif file.type == "application/pdf":
        Loader = PyPDFLoader

    # Use the file path directly - Chainlit already saved it to disk
    loader = Loader(file.path)
    documents = loader.load()
    docs = text_splitter.split_documents(documents)
    for i, doc in enumerate(docs):
        doc.metadata["source"] = f"source_{i}"
    return docs


def get_docsearch(file: AskFileResponse):
    docs = process_file(file)

    # Save data in the user session
    cl.user_session.set("docs", docs)

    # Create a unique namespace for the file
    embeddings = OpenAIEmbeddings()
    docsearch = Chroma.from_documents(
        docs, embeddings
    )
    return docsearch


@cl.on_chat_start
async def start():
    try:
        # Sending an image with the local file path
        await cl.Message(content="You can now chat with your pdfs.").send()
        files = None
        while files is None:
            files = await cl.AskFileMessage(
                content=welcome_message,
                accept=["text/plain", "application/pdf"],
                max_size_mb=20,
                timeout=180,
            ).send()

        file = files[0]

        msg = cl.Message(content=f"Processing `{file.name}`...")
        await msg.send()

        # No async implementation in the Pinecone client, fallback to sync
        docsearch = await cl.make_async(get_docsearch)(file)

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)
        retriever = docsearch.as_retriever(search_kwargs={"k": 4})
        
        # Create a prompt for QA with sources
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer the user's question based on the context provided. Always cite your sources."),
            ("user", "Context: {context}\n\nQuestion: {input}")
        ])
        
        # Create the chain using LCEL with RunnableLambda for explicit function wrapping
        chain = (
            {
                "context": retriever | RunnableLambda(format_docs),
                "input": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Store the retriever for later use
        cl.user_session.set("retriever", retriever)

        # Let the user know that the system is ready
        msg.content = f"`{file.name}` processed. You can now ask questions!"
        await msg.update()

        cl.user_session.set("chain", chain)
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        await cl.Message(content=f"An error occurred: {str(e)}").send()


@cl.on_message
async def main(message):
    try:
        chain = cl.user_session.get("chain")
        retriever = cl.user_session.get("retriever")
        
        # Get relevant documents first
        docs = await retriever.ainvoke(message.content)
        
        # Get the answer from the chain
        answer = await chain.ainvoke(message.content)
        
        # Create source elements from retrieved documents
        source_elements = []
        found_sources = []
        
        for i, doc in enumerate(docs):
            source_name = doc.metadata.get("source", f"source_{i}")
            text = doc.page_content
            found_sources.append(source_name)
            # Create the text element referenced in the message
            source_elements.append(cl.Text(content=text, name=source_name))
        
        if found_sources:
            answer += f"\n\nSources: {', '.join(found_sources)}"

        await cl.Message(content=answer, elements=source_elements).send()
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        await cl.Message(content=f"An error occurred: {str(e)}").send()