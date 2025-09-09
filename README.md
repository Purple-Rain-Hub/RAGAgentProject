# RAGAgentProject

Assistente RAG (Retrieval-Augmented Generation) per domande e risposte su contenuti di League of Legends. Il progetto indicizza documenti (testo e PDF) in un indice vettoriale e fornisce un'interfaccia di esecuzione per interrogare le fonti tramite un modello LLM con retrieval.

## Caratteristiche principali
- **Ingestion dati** da JSONL e PDF in `data/`.
- **Costruzione indice** persistito in `lolEmbs/` (docstore, vector store, image store, index store, graph store).
- **Uso di NLTK** per tokenizzazione e stopwords (dataset inclusi in `env/nltk_data/` per uso offline).
- **Entrypoint eseguibile** via `python -m RAGAgentProject`.

---

## Prerequisiti
- macOS (testato su Darwin 24)
- Python 3.13 (consigliato; altre versioni 3.10+ potrebbero funzionare)
- Git

Se usi un’altra versione di Python, assicurati di avere gli equivalenti pacchetti disponibili.

---

## Setup rapido
1) Clona il repo
```bash
git clone <url-del-repo> && cd RAGAgentProject
```

2) Crea e attiva l’ambiente virtuale
```bash
python3 -m venv env
source env/bin/activate
```

3) Crea un file `.env` con le chiavi necessarie, ovvero
"""
export OPENAI_API_KEY=TUA_CHIAVE
export GOOGLE_API_KEY=TUA_CHIAVE
export GOOGLE_ENGINE_KEY=TUA_CHIAVE
"""

4) Installa le dipendenze
```bash
pip install -r requirements.txt
```

5) Verifica che i dati NLTK siano disponibili (già presenti in `env/nltk_data/`). Se necessario, scarica/aggiorna manualmente:
```bash
python -m nltk.downloader -d env/nltk_data stopwords punkt
```

6) Esegui il progetto (crea/usa l’indice in `lolEmbs/`)
```bash
python -m RAGAgentProject
```

---

## Struttura del progetto
```text
/Users/manuel/Repo/RAGAgentProject/
  data/                          # Sorgenti dati
    champions_corpus.jsonl       # Corpus JSONL sui campioni
    items_corpus.jsonl           # Corpus JSONL sugli oggetti
    Spiegazione ... LOL ....pdf  # Documento PDF

  env/                           # Ambiente virtuale (opzionale, già pronto)
    nltk_data/                   # Dataset NLTK (stopwords, punkt, ...)

  lolEmbs/                       # Persistenza indice RAG
    docstore.json
    index_store.json
    graph_store.json
    default__vector_store.json
    image__vector_store.json

  RAGAgentProject/
    __main__.py                  # Entrypoint: python -m RAGAgentProject
    load_index.py                # Caricamento/creazione indice

  requirements.txt
  README.md
```

---

## Dati di input
- `data/champions_corpus.jsonl` e `data/items_corpus.jsonl`: file JSON Lines, un documento per riga. Ogni riga dovrebbe contenere campi testuali indicizzabili (es. `title`, `text`, ecc.).
- `data/Spiegazione Esaustiva Di League Of Legends — Per Agente Rag.pdf`: PDF informativo usato nell’indicizzazione.

Puoi aggiungere altri file in `data/` per arricchire l’indice.

---

## Indice e persistenza
- Alla prima esecuzione, l’app costruisce/aggiorna l’indice dai file in `data/` e lo salva in `lolEmbs/`.
- Alle esecuzioni successive, l’indice viene caricato da `lolEmbs/` per ridurre i tempi.

Se vuoi forzare una ricostruzione pulita, elimina la cartella `lolEmbs/` prima di eseguire.

---

## Esecuzione
Esegui il modulo principale:
```bash
python -m RAGAgentProject
```

In alternativa:
```bash
python RAGAgentProject/__main__.py
```

Nota: il comportamento specifico (prompt, query, logging) dipende dall’implementazione in `__main__.py` e `load_index.py`.

---

## Configurazione
Variabili tipiche che potresti voler impostare (se supportate dal tuo codice LLM/SDK):
- `OPENAI_API_KEY` o chiave del provider LLM scelto
- `LLAMA_CLOUD_API_KEY` o servizi equivalenti

Esempio export su macOS:
```bash
export OPENAI_API_KEY="<la-tua-chiave>"
```

---

## NLTK e problemi SSL su macOS
I dataset NLTK necessari (`stopwords`, `punkt`) sono già inclusi in `env/nltk_data/`. In alcuni ambienti macOS si possono verificare errori SSL durante il download.

Soluzioni consigliate:
1) Usare i dataset offline inclusi (nessun download necessario).
2) Se devi scaricare online, assicurati di avere i certificati aggiornati:
```bash
/Applications/Python\ 3.*/Install\ Certificates.command
```
3) In caso di proxy/firewall, imposta `SSL_CERT_FILE` o usa `pip install certifi` e configura il certificato:
```bash
python -c "import certifi, os; print(certifi.where())"
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
```

Se persiste l’errore, scarica manualmente i pacchetti con `python -m nltk.downloader -d env/nltk_data <pacchetto>`.

---

## Test rapidi
Sono disponibili esempi in `tests/`:
```bash
python tests/example.py
python tests/starter.py
```

---

## Dipendenze
Tutte le dipendenze sono in `requirements.txt`. Installa con:
```bash
pip install -r requirements.txt
```

Se usi Apple Silicon, eventuali librerie che richiedono build native potrebbero necessitare di `xcode-select --install`.

---

## Troubleshooting
- **Indice non trovato / vuoto**: elimina `lolEmbs/` e riesegui per ricostruire.
- **Errori NLTK (risorse mancanti)**: assicurati che `env/nltk_data/` contenga `stopwords` e `punkt` o esegui il downloader.
- **Errori SSL**: vedi sezione NLTK/SSL; aggiorna certificati su macOS.
- **Versione Python**: usa Python 3.13 come consigliato o ricrea il venv.

---

## Licenza
Progetto a uso personale/dimostrativo. Adatta la licenza secondo necessità.
