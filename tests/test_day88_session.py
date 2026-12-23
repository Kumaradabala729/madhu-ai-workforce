"""Consecutive turns on the existing rollback-only, revision-checked test fixture."""
import json
import os
import time
from pathlib import Path

from app.services.context_grounding import filter_subject_grounded_knowledge
from app.services.conversation_context import resolve_organization_conversation_context
from app.services.intent_detection import detect_intent
from app.services.knowledge_retrieval import retrieve_knowledge
from test_conversation_context_db import (
    create_knowledge, create_organization, db, test_engine, user,
)


def test_sixty_multilingual_fee_turns(db):
    org = create_organization(db)
    other = create_organization(db)
    prices = {"Python": 8000, "Java": 9500}
    for course, price in prices.items():
        create_knowledge(db, org, course + " Course")
        create_knowledge(db, org, course + " Course Fees", category="fees",
                         content=f"{course} course fee INR {price}.")
        create_knowledge(db, other, course + " Course Fees", category="fees",
                         content="Other tenant fee INR 1000.")
    history, measurements = [], []
    for turn in range(60):
        phrase, course = [
            ("Python course fee", "Python"), ("ఫీజు ఎంత?", "Python"),
            ("Python కాదు, Java ఫీజు ఎంత?", "Java"), ("फीस कितनी है?", "Java"),
            ("Java नहीं, Python की फीस कितनी है?", "Python"), ("fees entha?", "Python")
        ][turn % 6]
        began = time.perf_counter_ns()
        intent = detect_intent(phrase)
        after_intent = time.perf_counter_ns()
        context = resolve_organization_conversation_context(db, org.id, phrase, history=history[-8:])
        after_context = time.perf_counter_ns()
        rows = retrieve_knowledge(db, org.id, context.retrieval_query)
        evidence = filter_subject_grounded_knowledge(rows, context)
        end = time.perf_counter_ns()
        assert intent.primary_intent.intent == "fee_enquiry"
        assert context.resolved_subject == course and context.requested_attribute == "fee"
        assert evidence and all(item.organization_id == org.id for item in rows)
        assert all(item.title.startswith(course + " ") for item in evidence)
        assert any(str(prices[course]) in item.content for item in evidence)
        history.append(user(phrase))
        measurements.append(dict(turn=turn+1, intent=(after_intent-began)/1e6,
                                 context=(after_context-after_intent)/1e6,
                                 retrieval=(end-after_context)/1e6, total=(end-began)/1e6))
    if os.environ.get("MADHU_DAY88_METRICS") == "1":
        from sys import prefix
        name = Path(prefix).name.strip(".")
        folder = Path(__file__).resolve().parents[1] / "tmp/day88"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}-turns.json").write_text(json.dumps(measurements), "utf8")
