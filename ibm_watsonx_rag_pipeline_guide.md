# Building a RAG Pipeline with IBM watsonx and LangChain

This document provides a step-by-step walkthrough and explanation of the Jupyter Notebook code used to build a **Retrieval-Augmented Generation (RAG)** application utilizing **IBM watsonx.ai**, **LangChain**, and **ChromaDB**.

---

## Step 1: Package Installations

The first step installs the required Python libraries quietly (`-q`) or upgrades them (`-U`).

```python
# Installations
%pip install -q python-dotenv
%pip install -q langchain
%pip install -q langchain_chroma
%pip install -q langchain-community
%pip install -qU langchain_ibm
%pip install -qU langchain_community beautifulsoup4
%pip install -q ibm-watson-machine-learning
%pip install -U pysqlite3-binary
```

* **`python-dotenv`**: Loads environment variables (like API keys) from a `.env` file.
* **`langchain` & `langchain-community`**: Core frameworks for chaining LLM calls and loading external data.
* **`langchain_chroma`**: Integration for Chroma, an open-source vector database.
* **`langchain_ibm`**: Official LangChain integration for IBM watsonx models and embeddings.
* **`beautifulsoup4`**: Used under the hood by web loaders to parse HTML content.
* **`ibm-watson-machine-learning`**: IBM SDK used to configure model generation parameters.
* **`pysqlite3-binary`**: Provides a modern version of SQLite required by ChromaDB.

> **Note:** After running `%pip install`, you may need to restart your Jupyter kernel so the environment recognizes the newly installed packages.

---

## Step 2: SQLite Version Override

ChromaDB requires SQLite $\ge 3.35.0$. Many default Linux/cloud Python environments ship with an older version of SQLite. This block swaps the system's default `sqlite3` module with the newly installed `pysqlite3` binary.

```python
import sys
import pysqlite3

# Replace the default SQLite module with pysqlite3
sys.modules["sqlite3"] = pysqlite3

# Verify SQLite
import sqlite3

print("SQLite Version:", sqlite3.sqlite_version)
print("SQLite Path:", sqlite3.__file__)
```

* **Output Check:** Confirms the environment is now using SQLite `3.51.1` from the `pysqlite3` package.

---

## Step 3: Importing Modules

This section imports all necessary classes, utilities, and LangChain Expression Language (LCEL) components.

```python
import os
from dotenv import load_dotenv

from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import EmbeddingTypes

from langchain_ibm import WatsonxEmbeddings, WatsonxLLM
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

---

## Step 4: Configuring Credentials & Environment Variables

Loads the `.env` file and sets up the connection credentials for IBM Cloud's watsonx.ai service.

```python
load_dotenv(os.getcwd()+"/.env", override=True)

credentials = {
    "url": "https://us-south.ml.cloud.ibm.com",
    "apikey": os.getenv("WATSONX_APIKEY", "YOUR_FALLBACK_API_KEY"),
}

project_id = os.getenv("WATSONX_PROJECT_ID", "YOUR_FALLBACK_PROJECT_ID")
```

* **Security Best Practice:** Avoid hardcoding fallback API keys directly in notebooks if sharing publicly; rely strictly on `.env` files or secret managers.

---

## Step 5: Defining Knowledge Base URLs

A dictionary mapping descriptive names to 25 official IBM and Red Hat web pages covering `watsonx`, `Granite` models, `IBM Consulting`, and the `UFC` partnership.

```python
URLS_DICTIONARY = {
    "ufc_ibm_partnership": "https://newsroom.ibm.com/2024-11-14-ufc-names-ibm-as-first-ever-official-ai-partner",
    "granite.html": "https://www.ibm.com/granite",
    # ... (23 additional URLs)
    "ibm_consulting_advantage_info.html": "https://www.ibm.com/consulting/info/ibm-consulting-advantage"
}
COLLECTION_NAME = "askibm_2024"
```

---

## Step 6: Web Scraping & Document Loading

Iterates through the URLs, fetches the HTML content, extracts the text using `WebBaseLoader`, and stores them as LangChain `Document` objects.

```python
documents = []

for url in list(URLS_DICTIONARY.values()):
    loader = WebBaseLoader(url)
    data = loader.load()
    documents += data
```

* **Result:** `documents[0]` contains the raw scraped text (including excessive newlines `\n` and tabs) from the UFC partnership press release.

---

## Step 7: Text Cleaning (Whitespace Normalization)

Raw web scrapes contain large blocks of empty newlines and spaces from HTML formatting. This loop cleans the text by splitting on all whitespace and rejoining with single spaces.

```python
for doc in documents:
    doc.page_content = " ".join(doc.page_content.split()) # remove white space
```

---

## Step 8: Text Chunking (Splitting)

Large documents exceed the context window limits of embedding models and reduce retrieval precision. `RecursiveCharacterTextSplitter` breaks the cleaned documents into smaller, manageable chunks.

```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=0)
docs = text_splitter.split_documents(documents)
```

* **`chunk_size=512`**: Each text chunk has a maximum length of 512 characters.
* **`chunk_overlap=0`**: No characters are repeated between consecutive chunks.

---

## Step 9: Initializing Embeddings & Vector Store

To enable semantic search, text chunks must be converted into numerical vectors (embeddings) and stored in a vector database.

```python
embeddings = WatsonxEmbeddings(
    model_id="ibm/granite-embedding-278m-multilingual",
    url=credentials["url"],
    apikey=credentials["apikey"],
    project_id=project_id
)

vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectorstore.as_retriever()
```

1. **`WatsonxEmbeddings`**: Uses IBM's `granite-embedding-278m-multilingual` model to generate vector representations.
2. **`Chroma.from_documents`**: Embeds all chunks and indexes them in an in-memory Chroma vector store.
3. **`as_retriever()`**: Converts the vector store into a LangChain `Retriever` interface that fetches the most relevant chunks for a given query.

---

## Step 10: Configuring the Large Language Model (LLM)

Sets up the generative model (`ibm/granite-4-h-small`) and defines its decoding parameters.

```python
model_id = "ibm/granite-4-h-small"

parameters = {
    GenParams.DECODING_METHOD: 'greedy',
    GenParams.TEMPERATURE: 2,
    GenParams.TOP_P: 0,
    GenParams.TOP_K: 100,
    GenParams.MIN_NEW_TOKENS: 10,
    GenParams.MAX_NEW_TOKENS: 512,
    GenParams.REPETITION_PENALTY: 1.2,
    GenParams.RETURN_OPTIONS: {
        'input_tokens': True,
        'generated_tokens': True,
        'token_logprobs': True,
        'token_ranks': True,
    }
}

llm = WatsonxLLM(
    model_id=model_id,
    url=credentials.get("url"),
    apikey=credentials.get("apikey"),
    project_id=project_id,
    params=parameters
)
```

> **Troubleshooting Note on Output Quality:** 
> Notice in your notebook outputs that the LLM generated hallucinated or garbled text (e.g., *"The promotional tweet dated October?"* or *"datr.watston"*). This happens because **`TEMPERATURE: 2`** is extremely high, causing the model to sample wildly random tokens, and **`TOP_P: 0`** conflicts with sampling settings. 
> 
> **Recommended Fix:** For factual RAG tasks, set `GenParams.TEMPERATURE: 0.1` (or `0.0`) and `GenParams.TOP_P: 1.0`.

---

## Step 11: Building the Prompt Template & RAG Chain

Uses **LangChain Expression Language (LCEL)** to connect the retriever, prompt template, LLM, and output parser into a single runnable pipeline.

```python
template = """Generate a summary of the context that answers the question. Explain the answer in multiple steps if possible. 
Answer style should match the context. Ideal Answer Length 2-3 sentences.

{context}
Question: {question}
Answer:
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

### How the Chain Executes:
1. **`RunnablePassthrough()`**: Passes the user's input question directly to `{question}`.
2. **`retriever | format_docs`**: Searches ChromaDB for chunks matching the question, then joins their text with double newlines (`\n\n`) to populate `{context}`.
3. **`prompt`**: Injects `{context}` and `{question}` into the instructions template.
4. **`llm`**: Sends the formatted prompt to IBM watsonx to generate a response.
5. **`StrOutputParser()`**: Extracts the clean string output from the LLM response object.

---

## Step 12: Querying the RAG Pipeline

Finally, `.invoke()` runs end-to-end queries against your indexed IBM knowledge base.

```python
rag_chain.invoke("Tell me about the UFC announcement from November 14, 2024")
rag_chain.invoke("What is watsonx.data?")
rag_chain.invoke("What does watsonx.ai do?")
rag_chain.invoke("Where does IBM Main branch is there?")
```