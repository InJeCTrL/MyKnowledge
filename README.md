# MyKnowledge

## Introduction

This is a classic RAG project - personal knowledge base

- Use markitdown to uniform documents
- Use local model to enrich chunk text
- Use local embedding model to embed chunk text
- Use Google Gemini to perform online chat

## Prerequisite

1. Ollama
   > You need to pull models to embed and enrich chunks.
   >
   > As default, embedding model: nomic-embed-text , enrich model: deepseek-r1:8b

## Usage

```sh
# install dependencies
pip3 install -r requirements.txt

# source env var after changing env-sample.env
source env-sample.env

# fill vector db
python3 data_processor/vector.py

# chat
python3 chat.py
```