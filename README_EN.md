# ChatGLM + RAG PDF: Local PDF Passage Retrieval Prototype

[简体中文](README.md) | English | [Deutsch](README_DE.md)

A local retrieval experiment for Chinese PDF documents: extract text from text-bearing PDFs, split it into chunks, encode them with Sentence Transformers and rank passages using FAISS.

**The implemented component is retrieval, not a complete ChatGLM QA system.** ChatGLM answer generation, summarization, page-level citations and OCR are not implemented. The CLI returns source passages, not generated answers.

## Repository structure

| Path | Purpose |
|---|---|
| [scripts/build_index.py](scripts/build_index.py) | PDF → chunks → FAISS index file |
| [scripts/query.py](scripts/query.py) | Read an existing index and return ranked passages |
| [pdf_parser.py](src/chatglm_rag/parser/pdf_parser.py) | Text extraction using pdfplumber |
| [faiss_index.py](src/chatglm_rag/index/faiss_index.py) | text2vec-base-chinese encoding and IndexFlatL2 |
| [chatglm_rag.py](src/chatglm_rag/rag/chatglm_rag.py) | Retrieval function used by the CLI |
| [notebooks/01_prototype.ipynb](notebooks/01_prototype.ipynb) | Early PDF extraction example with mock text on error, not an executed QA notebook |
| [data/](data/) | Historical PDF and pickle index; do not use an index of unknown provenance for testing |
| [setup.py](setup.py), [requirements.txt](requirements.txt) | Early installation configuration with the limitations below |

## Getting started

### 1. Environment and dependencies

The source uses Python 3.10+ annotation syntax; create an isolated environment. The original `requirements.txt` pins PyTorch for CUDA 12.8 and places `--index-url` on the dependency line. The [pip requirements specification](https://pip.pypa.io/en/stable/reference/requirements-file-format/#global-options) documents this as a global option, not a per-package index setting. Do not assume the CUDA configuration is portable.

Suggested source-based setup (the complete dependency combination and model download were not validated in this audit):

```bash
git clone https://github.com/roclee2692/chatglm-rag-pdf.git
cd chatglm-rag-pdf
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Install PyTorch for your hardware first; see its official instructions, e.g.:
python -m pip install torch
# Legacy import path requires pre-1.0 LangChain interfaces; verify actual versions:
python -m pip install pdfplumber "langchain<1" sentence-transformers faiss-cpu
export PYTHONPATH="$PWD/src"
# Windows PowerShell: $env:PYTHONPATH = "$PWD\src"
```

Check [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) and platform compatibility. This is not a locked dependency set or a verified complete install.

[setup.py](setup.py) uses `find_packages(where="src")`, while parser and index lack `__init__.py`. Running package discovery returned only `chatglm_rag` and `chatglm_rag.rag`. An editable install does not prove that a wheel includes these subdirectories; the example uses an explicit source path rather than claiming validated packaging.

### 2. Build an index

Prepare a text-bearing PDF that you have permission to process. Specify explicit paths to avoid the historical Windows absolute path and default index file.

```bash
python scripts/build_index.py --pdf_path "/path/to/your.pdf" --out_path "data/index/my-document.pkl"
```

### 3. Retrieve passages

```bash
python scripts/query.py --index_path "data/index/my-document.pkl" --question "这篇文档主要讨论什么？"
```

The CLI requests five nearest passages by FAISS L2 distance, not a ChatGLM answer. Both commands use the same default model ID: `shibing624/text2vec-base-chinese`. First loading may require a network download; local encoding does not guarantee first-run offline operation. The saved index does not record the model revision; use the same model snapshot for indexing and querying, and rebuild when changing the model.

## Retrieval pipeline and limitations

1. pdfplumber extracts text-bearing pages and concatenates their text. An entirely textless PDF raises an error. OCR and page-level citations are absent.
2. RecursiveCharacterTextSplitter uses a 500-character chunk size and 75-character overlap.
3. Sentence Transformers encodes the chunks, converting embeddings to float32 for FAISS IndexFlatL2 (squared Euclidean distance). The default model's [Sentence Transformers configuration](https://huggingface.co/shibing624/text2vec-base-chinese/blob/main/sentence_bert_config.json) currently caps input at 128 tokens; characters and tokens are not interchangeable. Long chunks may be truncated for embedding but returned in full, so a displayed tail may not have influenced retrieval. This is a source/configuration limitation, not a measured recall loss.
4. The fixed top_k=5 can yield FAISS -1 padding if there are fewer than five chunks; Python's negative indexing then repeats the last passage. Do not interpret repeated output as independent hits. The isolated test in this audit reproduced this behavior.
5. The CLI uses `rag/chatglm_rag.py`; the separate [search.py](src/chatglm_rag/rag/search.py) imports an undefined HFEmbedder and is not the CLI entry point.

## Index security and privacy

The pickle contains **extracted source passages as well as FAISS data, not just vectors**. Do not publish indexes built from private PDFs or reuse indexes of unknown provenance. Unpickle trusted data only; see [Python's official documentation](https://docs.python.org/3/library/pickle.html). Test with newly created synthetic documents in a temporary directory. The provenance and rights of the historical sample and index are not verified here.

## Audit and test status

- On Python 3.12, the actual parser extracted text from a newly created synthetic two-page PDF.
- FAISS 1.16.1 and a **deterministic test-only substitute encoder** exercised the actual index and retrieval functions and a fresh synthetic pickle round trip. With six chunks the expected hit was ranked first in top-5; requesting five from two chunks repeated the final chunk.
- No real text2vec model was downloaded or run, and the bundled pickle was not loaded. Full CLI, CUDA, wheel and real semantic relevance were not validated.
- [tests/test_index.py](tests/test_index.py) is empty and the CI file is a placeholder; neither demonstrates passing tests.

## License

The root [LICENSE](LICENSE) contains MIT license text with placeholder copyright year and holder, unchanged by this documentation audit. Model, library and sample PDF licenses must be checked separately; the repository license is not a verification of source-material rights.
