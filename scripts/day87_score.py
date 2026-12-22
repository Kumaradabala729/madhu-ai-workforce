"""Summarize a local Day 87 review without storing any individual feedback."""
import json
import re
import sys
from collections import Counter
from pathlib import Path


def summarize(key, picks):
    if not key or any(
        type(row["id"]) is not int or row["id"] <= 0
        or row["voice"] not in ("Male", "Female")
        or row["original"] not in ("A", "B")
        for row in key
    ):
        raise ValueError("Invalid comparison key")
    answers = {row["id"]: row for row in key}
    if len(answers) != len(key) or any(type(p["id"]) is not int for p in picks):
        raise ValueError("Invalid trial identifiers")
    if len(picks) != len(answers) or {p["id"] for p in picks} != set(answers):
        raise ValueError("Review must contain every trial exactly once")
    totals = {"Male": Counter(), "Female": Counter()}
    for pick in picks:
        row = answers[pick["id"]]
        if pick.get("voice", row["voice"]) != row["voice"]:
            raise ValueError("Review voice does not match the trial")
        choice = pick["choice"]
        if choice in ("A", "B"):
            result = "original" if choice == row["original"] else "shortened"
        elif choice in ("", "No difference", "Both need work"):
            result = choice or "skipped"
        else:
            raise ValueError("Invalid response")
        totals[row["voice"]][result] += 1
    return totals


def score_review(path, root):
    review = json.loads(path.read_text("utf-8-sig"))
    run = review["run"]
    if not isinstance(run, str) or not re.fullmatch("[a-f0-9]{10}", run):
        raise ValueError("Invalid review identifier")
    if "picks" not in review:
        raise ValueError("Overall feedback cannot be counted as trial choices")
    key = json.loads((root / run / "key.json").read_text("utf-8-sig"))
    return summarize(key, review["picks"])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "tmp/day87"
    print(json.dumps(score_review(Path(sys.argv[1]), root), indent=2))
