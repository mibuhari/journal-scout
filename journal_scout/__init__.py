"""Journal Scout. Importing the package loads .env first, so every module sees its settings."""
from .llm import load_env as _load_env

ENV_FILE = _load_env()
