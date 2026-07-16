"""Shared Langfuse client, configured from the credentials in .env / config.py."""

from langfuse import Langfuse

import config

langfuse = Langfuse(
    public_key=config.LANGFUSE_PUBLIC_KEY,
    secret_key=config.LANGFUSE_SECRET_KEY,
    host=config.LANGFUSE_HOST,
)
