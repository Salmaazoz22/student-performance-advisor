## Vector Tool (Member 2 – Zeiad)

The vector tool gives the agent **semantic search over study guides**. When a student asks *how* to study, prepare for an exam or manage time, the agent calls `search_study_resources(query, top_k)` and gets the most relevant passages together with their source file, so the final answer can cite where the advice came from.

### Files

| File / folder | What it is |
|---|---|
| `data/documents/` | The study guides (`01_…md` to `10_…md`) |
| `data/documents/sources.md` | Where each guide came from (not indexed) |
| `vector/chunker.py` | Load → clean → split documents into chunks with metadata |
| `vector/build_index.py` | Embed the chunks, tag each one with a topic, store them in ChromaDB (rebuilds from scratch) |
| `artifacts/chroma_db/` | The persisted ChromaDB collection `study_resources` |
| `tools/vector_tool.py` | `search_study_resources()` — the function the agent calls |
| `tests/test_vector_tool.py` | Three sample queries + the empty-query case |
| `requirements_vector.txt` | Exact library versions used to build the index |

### Documents

Ten study guides (about 2,650-3,000 characters each), first written by Ziad as short guides and expanded by Salma Azoz with practical steps paraphrased from university learning centers and other reputable sources: spaced repetition and active recall, exam preparation, time management, note-taking, math and problem solving, programming/CS, concept mapping, test anxiety, group study (Feynman technique) and weekly planning. `sources.md` lists the origin and the sources of each guide and is **excluded** from the index.

### Chunking

- Chunk size **650** characters, overlap **100** characters (`DEFAULT_CHUNK_SIZE`, `DEFAULT_CHUNK_OVERLAP` in `vector/chunker.py`).
- Whitespace is normalised before splitting.
- With the current guides this gives **54 chunks** (5 or 6 per guide).
- Each chunk keeps its metadata: `source` (file name), `title` (first Markdown heading), `chunk_index` and `topic`.

### Topic tagging

Each chunk gets a `topic` from Rawan's shared list `data/graph/topics.csv`, so the vector tool and the graph tool use the same names. A topic is assigned only when its **full name** appears in the chunk as a whole word or phrase (for example *Derivatives*, *SQL Queries*). If no topic name appears, the chunk is tagged **`General Study Skills`**. With the current guides, all 54 chunks are `General Study Skills`: the guides are about study methods and do not name any course topic from `topics.csv`.

### Embeddings and storage

- Model: `sentence-transformers` **`all-MiniLM-L6-v2`** (384-dimensional vectors). It is downloaded from Hugging Face the first time it is used.
- Store: persistent ChromaDB collection **`study_resources`** with **cosine** distance, in `artifacts/chroma_db/`.
- The embedding model and the collection are loaded once and cached in memory, so repeated agent calls are fast.

### Installation

From the repository root:

```bash
pip install -r requirements_vector.txt
```

Use the exact `chromadb` version from `requirements_vector.txt`; a different version may not open the saved index.

### Rebuild the index

From the repository root:

```bash
python -m vector.build_index
```

This deletes `artifacts/chroma_db/`, re-chunks every document in `data/documents/`, re-tags the topics from `data/graph/topics.csv` and stores everything again. Optional flags: `--chunk-size`, `--chunk-overlap`, `--docs-dir`, `--topics-csv`, `--persist-dir`, `--collection-name`, `--embedding-model`.

Run it again whenever a document or `topics.csv` changes, and commit the new `artifacts/chroma_db/`.

### Using the tool

```python
from tools.vector_tool import search_study_resources

search_study_resources("how to prepare for a math exam", top_k=3)
```

Example output (passages shortened):

```python
{'status': 'success', 'tool': 'search_study_resources',
 'results': [
   {'text': '# Exam Preparation Strategies Start preparing early by listing all exam topics ...',
    'source': '02_exam_preparation_strategies.md', 'score': 0.7011},
   {'text': '...t each session on your calendar with what you will do, where, and for how long. ...',
    'source': '02_exam_preparation_strategies.md', 'score': 0.6035},
   {'text': '...naged. ## Before the Exam - Prepare well and early. Start a few weeks ahead, ...',
    'source': '08_test_anxiety_and_focus.md', 'score': 0.5844}]}
```

### Contract

`search_study_resources(query: str, top_k: int = 3) -> dict`

- `score` = 1 − cosine distance (0 to 1, higher is more similar). Results below **0.15** are dropped, so an unrelated question returns an empty `results` list instead of bad matches.
- The function **never raises**; problems come back as an error dictionary:

| `error_type` | When |
|---|---|
| `invalid_input` | `query` is empty or not text, or `top_k` is not a positive whole number |
| `index_not_found` | `artifacts/chroma_db/` does not exist — run `python -m vector.build_index` |
| `runtime_error` | ChromaDB or the embedding model failed (the message says why) |

```python
{'status': 'error', 'tool': 'search_study_resources',
 'error_type': 'invalid_input', 'message': 'query must not be empty'}
```

### Tests

```bash
pytest tests/test_vector_tool.py
```

The tests need the index in `artifacts/chroma_db/` and, on the first run, internet access to download the embedding model.
