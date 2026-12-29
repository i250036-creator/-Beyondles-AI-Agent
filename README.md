# Beyondles AI Agent

A support assistant for a sample automation company. Ask about pricing, follow up with a calculation, then check what the support policy covers. The example company, prices and policies are demo data.

[Open Streamlit demo](https://beyondles-ai-agent.streamlit.app) · [Inspect the Python app](./app.py) · [Upwork portfolio](https://www.upwork.com/freelancers/~01df000fe1bec0fc1f)

## Try a support conversation

| Ask | Check against the sample documents |
| --- | --- |
| Which package covers four agents? | The multi-agent package covers up to four agents for $1,500. |
| What would two of those packages cost? | The calculator should return $3,000 for two packages. |
| How long do free revisions last? | The support document specifies 14 days after delivery. |
| Can I get a refund after a month? | The documents do not state a refund policy. Check that the model acknowledges the missing information. |

These are manual evaluation prompts. Model responses may vary. The final question tests whether the model invents a policy.

## How it works

1. The app splits three embedded documents into chunks of up to 500 characters with 50 characters of overlap.
2. Hugging Face MiniLM embeddings populate an in-memory Qdrant collection. Each search returns the two nearest chunks.
3. LangGraph coordinates GPT-OSS 120B through OpenRouter, with tools for document retrieval, arithmetic and the server date.
4. Streamlit caches the shared reference index. Each browser session has its own agent, memory and conversation ID.

## Run locally

Use a fresh Python environment and install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Set `OPENROUTER_API_KEY` in Streamlit secrets. Keep the key out of source control. The first run downloads the embedding model and model requests may incur provider charges.

```bash
python -m streamlit run app.py
```

## Demo boundaries

Use fictional questions. The app sends prompts and retrieved text to a model provider. The agent chooses when to retrieve documents and the UI does not show citations. Memory is temporary. The calculator accepts short numeric expressions using parentheses and the four basic arithmetic operators.

For a session check, give one browser session a fictional reference name. Open an independent private browser session and verify that its chat starts empty and cannot recall that name.
