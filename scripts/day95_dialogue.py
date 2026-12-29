"""Offline synthetic continuity check. No provider, persistence, customer data or network."""
from collections import Counter
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"apps/api"))
os.environ.update(JWT_SECRET_KEY=secrets.token_hex(48),
                  DATABASE_URL="postgresql+psycopg://127.0.0.1:1/postgres",
                  HF_HUB_OFFLINE="1")

from app.schemas.conversation_context import MAX_CONTEXT_HISTORY_MESSAGES
from app.schemas.llm import LLMMessage
from app.services.conversation_context import resolve_conversation_context


def main():
    counts = Counter()
    for catalog in (("Python", "Java"), ("Python",)):
        messages = []
        java = "Java" in catalog
        for _ in range(10):
            for message, expected in (
                ("పైథాన్ కోర్సుకి ఎంత కట్టాలి?", "Python course fee"),
                ("సరేనండి", None),
                ("next batch ఎప్పుడండి?", "Python course schedule"),
                ("పైథాన్ కాదు జావా ఫీజు ఎంతైతదండి?", "Java course fee" if java else None),
                ("course enni months?", "Java course duration" if java else None),
                ("ఇప్పుడు మాట్లాడలేను", None),
                ("ఫీజెంతండి?", None),
                ("JavaScript లేదా Python?", None),
                ("క్లాసులు ఎప్పట్నుంచి?", None),
                ("Python course duration ఎంత?", "Python course duration"),
            ):
                history = messages[-MAX_CONTEXT_HISTORY_MESSAGES:]
                result = resolve_conversation_context(message, history=history, candidates=catalog)
                if expected is None:
                    if result.resolved_subject is not None:
                        raise ValueError("Unexpected topic reuse")
                    counts["no_subject"] += 1
                elif result.retrieval_query == expected:
                    counts["matched"] += 1
                else:
                    raise ValueError("Incorrect synthetic lookup")
                if result.original_message != message:
                    raise ValueError("Customer message changed")
                # Deliberately offer a conflicting assistant subject each turn.
                messages.extend((LLMMessage(role="user", content=message),
                                 LLMMessage(role="assistant", content="Java course")))
                counts["turns"] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
