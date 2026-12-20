# Changelog

## 0.1.0 (2026-12-20): first public release

- One search across OpenAlex, Crossref (all publishers or one publisher at a time), the Springer Nature
  and Scopus APIs, and the Elsevier, Wiley, Springer Nature and IEEE finder websites (in a browser you control).
- Filters on access model, SCImago/JCR quartile, APC, time to first decision, time to acceptance,
  acceptance rate, publisher and indexing; adjustable ranking weights.
- Source and reliability label on every value, plus the value exactly as published.
- Metric collection (`jscout harvest-metrics` / "Collect metrics" tab) from journal homepages,
  catalogue pages, Crossref article dates and SciRev, with resume and per-site skipping.
- Any LLM through `.env`: Gemini, OpenAI, Anthropic, OpenRouter, Groq, Mistral, DeepSeek, Azure,
  Ollama (local or on another computer) and OpenAI-compatible servers.
- DSPy optimization (MIPROv2 or GEPA) with a leakage-free training set and held-out MRR@10.
