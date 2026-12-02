# OC Esports RAG Chatbot

A retrieval-augmented chatbot that answers prospective students' questions about
Oklahoma Christian University Esports, using only the program's own documents.
Built for CMSC 3123 – AI Technologies (Final Project, solo).

## How it works

- Documents in `data/` are embedded locally with `nomic-embed-text` and stored
  in a ChromaDB vector index (`chroma_db/`).
- Questions are answered by `gemma3:4b` running locally through Ollama — no
  cloud API, no API keys, no data leaves the machine.
- Answers come only from the retrieved documents. If the answer is not in the
  documents, the bot says so instead of guessing, and cites its sources.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- Windows (commands below are for CMD / PowerShell)

## Setup

```cmd
cd C:\Users\gursu\esports-chatbot
python -m venv venv
venv\Scripts\activate.bat
pip install llama-index llama-index-llms-ollama llama-index-embeddings-ollama llama-index-vector-stores-chroma chromadb python-dotenv
```

Pull the two local models (about 3.6 GB total):

```cmd
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

## Build the index

```cmd
python build_index.py
```

This reads the files in `data/` and builds `chroma_db/`. Rebuild it whenever a
document in `data/` changes:

```cmd
rmdir /s /q chroma_db
python build_index.py
```

## Run the chatbot

```cmd
python chat.py
```

Ask a question, for example:

- Who is the director?
- When are tryouts held?
- Is there a scholarship?
- Tell me about FIFA

Type `q` to quit.

## Project files

| File | What it is |
| --- | --- |
| `chat.py` | Question-answer loop (Gemma + ChromaDB) |
| `build_index.py` | Builds the vector index from `data/` |
| `data/oc_esports_facts.txt` | The source document: teams, rosters, tryouts, scholarships, requirements, results, practice schedule |

## Data

The source document is `data/oc_esports_facts.txt`, written from the
program's August 2026 mandatory-meeting rosters (12 teams, 40 players + 8 new students) and
the director's own answers about tryouts, scholarships, eligibility
(minimum 2.0 GPA), practice hours, leagues (PCL, ECAC, NECC) and recent
tournament results. An older scrape of the OC Esports web page
(`esports_page.txt`) is kept as a backup outside `data/` because it lists a
former director and conflicts with the current facts.

## Notes

- The bot runs on CPU; the first answer can take up to a minute.
- `venv/` and `chroma_db/` are not committed — both are rebuilt from the
  steps above. The index is rebuilt, not shipped, so the committed documents
  are the single source of truth.
