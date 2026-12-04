"""Shared text preprocessing and corpus loading utilities for TP3."""

import csv
import re
from pathlib import Path


def preprocess_text(text: str) -> list[str]:
    """
    Lowercase text and extract alphanumeric tokens consistently.
    Handles empty or whitespace-only inputs safely by returning an empty list.
    """
    if not text:
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


def load_corpus(csv_path: str | Path) -> dict[str, str]:
    """Load document IDs and raw text from a CSV file with columns (doc_id, text)."""
    corpus = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            corpus[row["doc_id"].strip()] = row["text"]
    return corpus


def preprocess_corpus(corpus: dict[str, str]) -> dict[str, list[str]]:
    """Apply the shared preprocessing function to every document in the corpus."""
    return {doc_id: preprocess_text(text) for doc_id, text in corpus.items()}
