import asyncio
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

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

# impostiamo agente
# TODO: rendere il prompt di sistema più specifico a quello che dobbiamo fare
agent = FunctionAgent(
    tools=[search_documents],
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="""Sei un assistente che cerca tra i documenti per rispondere a delle domande"""
)

# Creiamo il context e poi glielo forniamo ad ogni query
ctx = Context(agent)

async def main():
    print("Inserisci la tua domanda: ")
    query = input()
    response = await agent.run(query, ctx=ctx)
    print(response)

if __name__ == "__main__":
    asyncio.run(main())