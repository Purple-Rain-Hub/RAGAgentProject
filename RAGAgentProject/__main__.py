import asyncio
import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI
from llama_index.tools.google.search.base import GoogleSearchToolSpec

load_dotenv()

# Embedding dei documenti + impostato query engine su embedding
# TODO: loadare embs da un altro file e crearli solo quando necessari
documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

# Funzione tool per cercare nei documenti forniti
async def search_documents(query: str) -> str:
    response = await query_engine.aquery(query)
    return str(response)

google_tool = GoogleSearchToolSpec(key=os.getenv("GOOGLE_API_KEY"), engine=os.getenv("GOOGLE_ENGINE_KEY"))
async def search_google(google_query: str):
    results = await google_tool.agoogle_search(google_query)
    return results

# impostiamo agente
# TODO: rendere il prompt di sistema più specifico a quello che dobbiamo fare
agent = FunctionAgent(
    tools=[search_documents, search_google],
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="""Sei un assistente che cerca tra i documenti e su google per rispondere a delle domande"""
)

async def main():
    ctx = Context(agent)
    while True:
        print("Inserisci la tua domanda (scrivi \"exit\" per uscire o \"reset\" per resettare la chat): ")
        query = input()
        if query == "exit":
            break
        if query == "reset":
            ctx = Context(agent)
            print("Context resettato.")
            continue
        response = await agent.run(query, ctx=ctx)
        print(response)

if __name__ == "__main__":
    asyncio.run(main())