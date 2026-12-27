# ChunkStudio — Interactive Document Chunking Visualizer

ChunkStudio demonstrates four ways a retrieval-augmented generation (RAG) system can split a document before embedding it. Each Python exercise uses the same synthetic handbook; `chunking.html` is a standalone visualizer that works locally and on GitHub Pages.

> **Fictional sample:** Helios Labs is fictional. The document describes no real organization or events.

## Requirements and setup (Windows PowerShell)

Use Python 3.11 or newer. The semantic and tokenizer exercises download the `all-MiniLM-L6-v2` model the first time they run.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the exercises

Each command prints the generated chunks and writes structured JSON to `output/`.

```powershell
python fixed_size.py --chunk-size 100 --overlap 20
python recursive_chunking.py --chunk-size 500 --overlap 80
python structure_chunking.py --max-chars 600
python semantic_chunking.py
```

The semantic exercise chooses its default threshold from the 20th percentile of the adjacent-sentence cosine similarities. Supply `--threshold 0.2` to choose one explicitly. Each script also accepts `--output <path>` to write its JSON somewhere else.

## Build and open the visualizer

`chunking.html` is a self-contained page. Open it directly without running a local server:

```powershell
start chunking.html
```

To regenerate the embedded Python results and source after changing the document or exercises:

```powershell
python build_html.py
start chunking.html
```

The builder refreshes the four JSON files in `output/` and the generated `chunking.html`. The interactive page offers actual-result and browser-simulation modes, strategy-specific controls, playback, a document map and preview, chunk cards, statistics, warnings, explanations, and embedded Python source.

Run the focused exercise tests with:

```powershell
python -m unittest discover -s tests
```

## GitHub Pages

Push the repository, enable GitHub Pages for the desired branch and folder, then open:

`https://<user>.github.io/<repo>/chunking.html`

No runtime server, build step, or external JavaScript library is needed to view the committed HTML page.

## Exercises

| File | Strategy |
| --- | --- |
| `fixed_size.py` | Fixed-size token windows from the `all-MiniLM-L6-v2` tokenizer, with exported real token offsets |
| `recursive_chunking.py` | LangChain `RecursiveCharacterTextSplitter` |
| `structure_chunking.py` | Markdown heading sections with paragraph merging and heading-path metadata |
| `semantic_chunking.py` | Sentence embeddings and adjacent cosine-similarity boundaries |
| `build_html.py` | Embeds default Python results and exercise source into the standalone page |

## Limitations

- The project uses one short, synthetic sample document; behavior should not be generalized to other corpora.
- Sentence splitting uses a simple regular expression and may not handle abbreviations or all languages.
- Structure detection recognizes Markdown `#` headings only.
- Semantic chunking can produce uneven sizes; production systems often add a maximum-size cap.
- This project compares chunk boundaries only. It does not measure retrieval quality or use a vector database.
