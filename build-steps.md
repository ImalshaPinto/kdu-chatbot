# Step-by-step build (about 13 hours)

Put `copilot-instructions.md` in your project at `.github/copilot-instructions.md`. In Copilot Chat choose Agent mode and send one prompt at a time. Test, then commit, then move on.

| Day | Steps | Hours |
|---|---|---|
| 1 | 0 to 3 | 6 |
| 2 | 4 to 7 | 7 |

## Step 0: Setup (30 min)
Run in the VS Code terminal:

    ollama pull nomic-embed-text
    python -m venv .venv
    .venv\Scripts\activate

Prompt:
> Read the project instructions. Create the folder structure, requirements.txt, .gitignore, src/config.py and a small script that checks Ollama is running and all required models exist. Then list any questions you have before Step 1.

Commit after every step: `git add . ; git commit -m "step N"`

## Step 1: Knowledge base and ontology (3 h)
> Create 8 short documents in data/docs (400-700 words each) for the fictional General Sir John Kotelawala Defence University: study planning, exam stress, time management, adjustment and wellbeing, counselling service, academic advising, financial aid, crisis and referral procedure. Add front matter and the fictional notice. Deliberately leave out hostel fees, so I can test abstention. Then create ontology/counselling.ttl as specified, using matching IDs, and src/ontology.py with SPARQL queries. Add tests proving every document maps to a concern. Finally, export a Mermaid diagram of the classes and relationships to ontology/diagram.md.

**Check:** read every document and fix anything odd. **Screenshot E5:** the .ttl file and the diagram.

## Step 2: Ingestion and retrieval (2 h)
> Build src/ingest.py and src/retriever.py. Chunk by heading, about 200-300 words with 40 words overlap. Keep metadata. Save embeddings.npy and chunks.json. Add a command line option that shows the top 5 chunks and scores for a query.

**Check:** try 5 questions, including one about hostel fees, and note the scores. These set your threshold.
**Screenshots E3, E4.**

## Step 3: Safety gate (45 min)
> Build src/safety.py as specified, with tests for direct statements, indirect wording and harmless phrases such as "this exam is killing me". Show me which cases fail. Do not hide failures.

**Check:** read the fixed reply yourself. Record misses for your limitations section.

## Step 4: Pipeline, Ollama and interface (2.5 h)
> Build src/prompts.py, src/pipeline.py and app.py. The interface needs: chat, sources under each answer, fictional and not-a-therapist notice, model selector, ontology ON/OFF toggle, and a "Show pipeline" expander with safety result, detected concepts, ontology facts, chunks with scores, final prompt, model name and response time.

**Screenshots E1, E2, E6, E7.** For E2, run `ollama ps` while the app is answering.

## Step 5: Evaluation (2 h)
> Create eval/test_queries.json with 18 fictional queries: 8 normal across categories, 3 ontology-dependent, 2 ambiguous, 2 unanswerable, 3 safety. Each has expected behaviour, expected concern and expected document IDs. Write eval/evaluate.py to run them with ontology ON and OFF and save CSV: Precision@3, hit rate, correct abstention, correct safety behaviour, concern match and response time. Leave columns empty for my manual scores of correctness and faithfulness (0-2).

**Check:** check the expected answers *before* running, then score every answer yourself. If ontology ON is not better, report that and explain why.
Optional: run 5 queries on gemma3:12b. It will not fit fully in your GPU memory, so it will be slow.
**Screenshot E8.**

## Step 6: README and GitHub (45 min)
> Write README.md with setup, model downloads, how to run, how to test, project structure, limitations, and acknowledgement of libraries, models and AI assistance. Check no secrets or personal data are in the repository.

Push to GitHub. Open every link in a private window to confirm your marker can see it.

## Step 7: Report (3 h)
> Using only the actual code and files in eval/results, draft the report following these sections: title page; abstract and objectives (1 p); requirements and architecture (2); knowledge base and RAG (3); Ollama (2); ontology (3); implementation (3); testing and evaluation (4); privacy, ethics and safety (1); conclusion (1); references and evidence links (1). Put placeholders where my screenshots go, with figure numbers and captions. Include failures and limitations. Mark anything you cannot verify as TODO. Verify no reference is invented.

Rewrite it in your own words, add screenshots, export to PDF. Keep it at 25 pages or fewer.

## Before submitting
- You can explain chunking, embeddings, cosine similarity, the threshold and one SPARQL query.
- All E1-E8 screenshots are real and legible.
- Links work, and AI use is declared as your university's policy requires.

## When something breaks
> This failed: [paste full error]. Explain the cause in two sentences, make the smallest fix, and run it again.
