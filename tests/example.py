import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY non impostata. Crea un file .env nella root del progetto con la riga 'OPENAI_API_KEY=la_tua_chiave' e riprova."
    )

Settings.llm = OpenAI(model="gpt-4o-mini")

documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()
response = query_engine.query("cosa faceva alle 9:00 di mattina")
print(response)