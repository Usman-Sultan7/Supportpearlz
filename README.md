# 🛡️ SupportPearlz: RAG Customer-Support Assistant

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://support-pearlz.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-0F2742?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-0F2742?style=flat-square&logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20store-0F2742?style=flat-square)
![Pydantic](https://img.shields.io/badge/Pydantic%20Settings-0F2742?style=flat-square&logo=pydantic&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-0F2742?style=flat-square&logo=streamlit&logoColor=white)

A retrieval-augmented generation (RAG) assistant that answers customer questions about products, warranties, shipping and returns **only from the company's own documents**, and politely refuses anything outside that scope.

**Scenario:** a practice project for *Pearlz Home Systems*, a fictional home water-purification and climate-control brand. The knowledge base is sample data written for this project.

**Live demo:** https://support-pearlz.streamlit.app/ (needs your own OpenAI API key; the free app may take ~30 seconds to wake up)

**Demo video, slides and notes:** in [`docs/`](docs/)

---

## Features

- **Real API-key check.** The key is verified with a live call (`client.models.list()`) before the dashboard unlocks, and it is kept in the session only.
- **Knowledge base of 9 Markdown documents:**
  - product manuals: AquaPure 500, AirPearl Pro, Smart Thermostat
  - warranty, extended warranty, returns and refunds, shipping and installation policies
  - troubleshooting FAQs
- **Automatic indexing.** On the first run the app splits the documents into 500-character chunks with a 50-character overlap, embeds them with `text-embedding-3-small` and saves a FAISS index to `data/vector_store/`. The index is rebuilt automatically whenever a document changes (a content fingerprint is stored next to it).
- **Sources shown.** Every answer has a *Sources* expander listing the documents and excerpts it was based on.
- **Grounded answers.** An LCEL chain (retriever → prompt → `gpt-4o-mini` → output parser) answers from the top 4 most similar chunks. It says so when a question is out of scope instead of making something up.
- **Quick-topic buttons** for common questions (warranty, shipping, returns, product specs) plus a chat history.
- **Clean code layout.** Configuration (Pydantic Settings), ingestion, retrieval, chains and logging live in separate modules, and logs go to the console and to `supportpearlz.log`.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion [Ingestion, first run]
      A[data/knowledge_base/*.md] --> B[Chunk 500 / overlap 50]
      B --> C[text-embedding-3-small]
      C --> D[(FAISS index<br/>data/vector_store)]
    end
    Q[Customer question] --> R[Retriever, k=4]
    D --> R
    R --> P[Grounded support prompt]
    P --> L[gpt-4o-mini]
    L --> O[Answer in chat]
```

## Project structure

```text
Supportpearlz/
├── docs/                           # demo video, presentation and notes
└── supportpearlz/
    ├── app.py                      # Streamlit UI: key check, quick topics, chat
    ├── requirements.txt
    ├── data/
    │   └── knowledge_base/         # 9 Markdown source documents
    └── src/
        ├── config.py               # Pydantic Settings (.env support)
        ├── ingestion/
        │   ├── build_index.py      # load → split → embed → save the FAISS index (+ fingerprint)
        │   └── loaders.py          # PDF / TXT / MD / CSV loaders (for future use)
        ├── retrieval/retriever.py  # load the FAISS index, similarity retriever (k=4)
        ├── chains/rag_chain.py     # LCEL RAG chain and prompt
        └── utils/logging_setup.py  # console and file logging
```

## Run it locally

```bash
git clone https://github.com/Usman-Sultan7/Supportpearlz.git
cd Supportpearlz\supportpearlz
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Paste your OpenAI API key. The first time you unlock the dashboard, the app builds the FAISS index, which takes a few seconds. If you edit the documents, the index is rebuilt automatically on the next start.

## Tech stack

Python · LangChain (LCEL, `DirectoryLoader`, `RecursiveCharacterTextSplitter`) · OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) · FAISS (`faiss-cpu`) · Pydantic Settings · Streamlit

## Limitations and next steps

- Each question is answered on its own; earlier chat turns aren't used as context.
- `loaders.py` (PDF/CSV support) isn't used by the index builder yet.

## Author

**Usman Sultan**, Python & Generative AI Developer
[LinkedIn](https://www.linkedin.com/in/usman-sultan-b16a53356/) · [Portfolio](https://usman-sultan7.github.io/) · [GitHub](https://github.com/Usman-Sultan7)
