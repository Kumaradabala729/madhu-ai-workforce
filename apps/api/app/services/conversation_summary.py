
import re
from typing import Sequence

from app.models.message import Message


def generate_conversation_summary(
    messages: Sequence[Message],
    max_messages: int = 12,
    max_chars_per_message: int = 300,
    max_total_chars: int = 2000,
) -> str:
    """
    Generate a deterministic, extractive conversation summary.

    This local implementation does not use an external AI model.
    It preserves the original message meaning by extracting text
    from the conversation rather than inventing new information.
    """

    if not messages:
        return ""

    if max_messages < 1 or max_chars_per_message < 1:
        raise ValueError("Summary limits must be positive")

    if max_total_chars < 1:
        raise ValueError("max_total_chars must be positive")

    selected_messages = list(messages)

    if len(selected_messages) > max_messages:
        selected_messages = selected_messages[-max_messages:]

    summary_lines = []
    total_chars = 0

    for message in selected_messages:
        content = re.sub(r"\s+", " ", (message.content or "")).strip()

        if not content:
            continue

        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message].rstrip() + "..."

        role = (message.role or "unknown").strip().capitalize()

        line = f"- {role}: {content}"

        remaining = max_total_chars - total_chars

        if remaining <= 0:
            break

        if len(line) > remaining:
            if remaining <= 3:
                break

            line = line[:remaining - 3].rstrip() + "..."

        summary_lines.append(line)
        total_chars += len(line) + 1

    if not summary_lines:
        return ""

    return "\n".join(summary_lines)
