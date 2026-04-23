# RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) pipeline built with LangChain, LlamaIndex, FAISS, and OpenAI.

## Architecture

```
Documents (PDF/DOCX/HTML/TXT/MD)
        │
        ▼
┌───────────────────┐
│  LangChain Loaders│  ingest/loaders.py
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ LangChain Splitter│  ingest/chunker.py
│ Fixed | Recursive │
└────────┬──────────┘
         │
         ▼
┌───────────────────────────────┐
│  LlamaIndex + OpenAI Embedding│  retrieval/embedder.py
│  text-embedding-3-small       │
└────────┬──────────────────────┘
         │
         ▼
┌───────────────────┐
│ FAISS VectorStore │  retrieval/store.py
│ (cosine, top-5)   │
└────────┬──────────┘
         │
         ▼
┌───────────────────────────────┐
│ LlamaIndex RetrieverQueryEngine│  generation/generator.py
│ GPT-4o-mini + grounding prompt │
└────────┬───────────────────────┘
         │
         ▼
┌───────────────────┐
│   Gradio Chat UI  │  ui/app.py
└───────────────────┘
```

## Project Structure

```
rag_chatbot/
├── ingest/
│   ├── loaders.py        # LangChain loaders: PDF, DOCX, HTML, TXT, MD
│   └── chunker.py        # Fixed-size + recursive chunking strategies
├── retrieval/
│   ├── embedder.py       # OpenAI text-embedding-3-small via LlamaIndex Settings
│   └── store.py          # FAISS index: build, save, load, retrieve (cosine, top-5)
├── generation/
│   └── generator.py      # GPT-4o-mini + grounding system prompt + citation enforcement
├── eval/
│   └── evaluator.py      # RAGAS metrics + precision@5 + experiment log
├── ui/
│   └── app.py            # Gradio chat interface
├── data/                 # Drop your documents here
├── ingest_pipeline.py    # CLI: load → chunk → embed → index
├── eval_pipeline.py      # CLI: evaluate retrieval + RAGAS + save experiment log
├── eval_dataset.json     # 30 QA pairs for evaluation
├── requirements.txt
└── .env.example
```

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key (required) |

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

## Setup

```bash
# 1. Create and activate a virtual environment
py -3.11 -m venv venv
venv\Scripts\activate.bat

# 2. Install dependencies
venv\Scripts\pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Running Ingestion

Place your documents (PDF, DOCX, HTML, TXT, MD) into the `data/` directory, then run:

```bash
# Using recursive chunking (recommended)
python ingest_pipeline.py

# Using fixed-size chunking
python ingest_pipeline.py --strategy fixed
```

This will embed all documents and build a FAISS index in `./storage/`.

## Running the Chat UI

```bash
python ui/app.py
```

Open the URL shown in the terminal (default: http://localhost:7860).

## Running Evaluation

The evaluation dataset (`eval_dataset.json`) must contain at least 30 question-answer pairs.
Update `ground_truth_source` values to match your actual document filenames.

```bash
python eval_pipeline.py --qa_file eval_dataset.json
```

This will:
1. Build indexes for both chunking strategies and compare retrieval precision@5.
2. Run RAGAS evaluation (faithfulness, answer_relevancy, context_precision).
3. Save the experiment log to `./eval_results/experiment_log.csv`.

## Chunking Strategy Comparison

| Strategy | Splitter | Preserves boundaries | Notes |
|---|---|---|---|
| `fixed` | `CharacterTextSplitter` | No | Fast, simple, may cut mid-sentence |
| `recursive` | `RecursiveCharacterTextSplitter` | Yes | Default; splits on `\n\n`, `\n`, `.` etc. |

Both strategies use: chunk size ≈ 512 tokens, overlap ≈ 25%.
