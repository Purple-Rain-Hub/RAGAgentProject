from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
import os


def _validate_index_persistence(persist_dir):
    """Check that all required files to load the index are present and non-empty."""
    required_files = [
        "docstore.json",
        "index_store.json",
        "graph_store.json",
        "default__vector_store.json",
    ]

    missing_or_empty = []
    for filename in required_files:
        file_path = os.path.join(persist_dir, filename)
        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            missing_or_empty.append(filename)

    return len(missing_or_empty) == 0, missing_or_empty


async def create_index():
    try:
        print("Creando l'indice vettoriale...")
        
        documents = SimpleDirectoryReader("data").load_data()

        # Crea l'indice dai documenti
        index = VectorStoreIndex.from_documents(documents)
        # Assicurati che la cartella di persistenza esista e salva
        os.makedirs("./lolEmbs", exist_ok=True)
        index.storage_context.persist(persist_dir="./lolEmbs")
        
        print("Indice creato con successo")

        return index
    except Exception as e:
        print ("Errore nella creazione dell'index: " + str(e))


async def load_index():
    try:
        print("Cercando di caricare l'indice vettoriale..")

        persist_dir = "./lolEmbs"

        # Verifica che la cartella esista e contenga tutti i file necessari
        if not os.path.isdir(persist_dir):
            print("Cartella dell'indice non trovata. Avvio creazione dell'indice...")
            return await create_index()

        is_valid, problems = _validate_index_persistence(persist_dir)
        if not is_valid:
            details = ", ".join(problems) if problems else "file richiesti mancanti"
            print(f"Indice incompleto o corrotto (mancanti/vuoti: {details}). Avvio creazione dell'indice...")
            return await create_index()

        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)

        index = load_index_from_storage(storage_context)

        print("Indice caricato con successo")

        return index

    except Exception as e:
        print ("Errore nel caricamento dell'index: " + str(e))
        return None