import asyncio
import os
from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI
from llama_index.tools.google.search.base import GoogleSearchToolSpec
from RAGAgentProject.load_index import load_index

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY non impostata. Crea un file .env nella root del progetto con la riga 'OPENAI_API_KEY=la_tua_chiave' e riprova."
    )

# Controllo semplice per le chiavi di Google Search
if not os.getenv("GOOGLE_API_KEY") or not os.getenv("GOOGLE_ENGINE_KEY"):
    raise RuntimeError(
        "Chiavi Google mancanti. Aggiungi 'GOOGLE_API_KEY' e 'GOOGLE_ENGINE_KEY' al file .env e riprova."
    )

# Query engine verrà inizializzato all'avvio dell'app (contesto async)
query_engine = None

# Funzione tool per cercare nei documenti forniti
async def search_documents(query: str) -> str:
    response = await query_engine.aquery(query)
    return str(response)

google_tool = GoogleSearchToolSpec(key=os.getenv("GOOGLE_API_KEY"), engine=os.getenv("GOOGLE_ENGINE_KEY"))
async def search_google(google_query: str):
    results = await google_tool.agoogle_search(google_query)
    print("\n USANDO RICERCA ONLINE")
    return results

# impostiamo agente
# TODO: rendere il prompt di sistema più specifico a quello che dobbiamo fare
agent = FunctionAgent(
    tools=[search_documents, search_google],
    llm=OpenAI(model="gpt-4o-mini"),
    system_prompt="""Sei un assistente che aiuta i giocatori di League of legends. Ogni volta che ricevi una domanda, inizia cercando tra i documenti interni per fornire una risposta. Dopo aver fornito la risposta basata sui documenti, esegui sempre una ricerca su internet per confermare e consolidare le informazioni. Presenta la risposta finale solo dopo aver confrontato i dati interni (sempre aggiornati all'ultima patch) con quelli trovati online. Sii preciso e diretto nelle tue risposte, la priorità e aiutare il giocatore a vincere. Richiedi all'utente maggiori informazioni sulla sua situazione se possono aiutare a creare una soluzione migliore che lo aiuti a vincere"""
)

async def main():
    try:
        global query_engine
        # Embedding dei documenti + impostiamo il query engine (async)
        index = await load_index()
        if index is None:
            raise Exception("impossibile inizializzare l'indice. Controlla i log sopra.")

        query_engine = index.as_query_engine()
        ctx = Context(agent)
        while True:
            print("\n Inserisci la tua domanda (scrivi \"exit\" per uscire o \"reset\" per resettare la chat): \n")
            query = input()
            print("\n")
            if query == "exit":
                break
            if query == "reset":
                ctx = Context(agent)
                print("Context resettato.")
                continue
            response = await agent.run(query, ctx=ctx)
            print(response)
            print("==================")
    except Exception as e:
        print("\nErrore nella funzione main: " + str(e))

if __name__ == "__main__":
    asyncio.run(main())