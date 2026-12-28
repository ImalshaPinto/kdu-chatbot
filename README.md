# KDU Student Handbook Chatbot

A local ontology-enhanced RAG chatbot for questions from the supplied General Sir John Kotelawala Defence University student handbook materials.

## Requirements

- Windows 10 or later
- Python 3.13
- Ollama
- Models: `llama3.2:latest` and `nomic-embed-text:latest`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

## Rebuild and Run

```powershell
python -m src.ingest
python -m scripts.check_ollama
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## Tests

```powershell
python -m pytest
```

## Knowledge Sources

The Markdown handbook files are in `data/docs/`. The FAQ source is also listed in [data/docs/student_handbook.md](data/docs/student_handbook.md). The ontology is in [ontology/counselling.ttl](ontology/counselling.ttl).

This project runs locally. It does not save chat history to disk. Handbook and counselling questions should be answered only from the supplied evidence; crisis safety replies do not call the language model.
