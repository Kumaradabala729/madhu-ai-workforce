# Day 86 conversation intelligence

## Local development checkpoint

Day 85 closed at 4222a85. Voice training and final voice selection remain deferred. This work uses synthetic education enquiries, the existing opt-in conversation context and mock generation. It adds no provider, database migration, production switch or external action.

## Expected behavior

| Customer turns in order | Expected outcome |
| --- | --- |
| Python కోర్సు గురించి చెప్పండి → ఫీజు ఎంత? | Look up Python course fees. Keep the customer's words in the last message. |
| Python duration → Python కాదు, Java ఫీజు ఎంత? → फीस कितनी है? | Look up Java fees on both fee turns. |
| Python course → Python కాదు, Unknown → ఫీజు ఎంత? | Ask which course in Telugu. Do not reuse Python. |
| Python course → తర్వాతి బ్యాచ్ ఎప్పుడు? | Look up the Python batch schedule. |
| మీ సర్వీస్ బాగోలేదు | Recommend human assistance and instruct the model to respond empathetically without sarcasm. |
| I need a human resources course | Avoid interpreting the course name as a handoff request. |

The resolver accepts a limited set of complete Telugu, Hindi and mixed-language phrases. A correction needs distinct known courses. Assistant history cannot establish a course. Context resolution remains opt-in.

The spoken correction “Python కాదు, Java గురించి అడుగుతున్నాను” changes the active course to Java. Additional variants include “ఫీజు ఎంతండీ?”, “ఫీజు ఎంతైతది?” and “నెక్స్ట్ బ్యాచ్ ఎప్పుడు?”. These are synthetic prompts for review. No accent, district or dialect is inferred from a phrase.

For requests with intent guidance or conversation context, the style instruction allows one short self-directed joke only for five matching playful openings with empty or greeting-only history. Otherwise it directs the model to skip jokes. The instruction cannot guarantee model compliance. A sarcastic complaint such as “బలే సర్వీస్ అండి, ఇంకా కాల్ రాలేదు!” is treated as a request for help.

The generation check rejects selected claims of completed transfers, refunds, bookings and guaranteed jobs. For a resolved course fee question, it compares marked prices and bare figures of three or more digits against a single fee total in the course evidence included in the prompt. It excludes recognized deposit and discount clauses, blocks conflicting totals and falls back for selected written price and scale expressions. It preserves attempt metadata when falling back. Handoff suggestions never execute transfers.

## Validation scope

Run tests/test_day86_conversations.py with the API package on the Python path. The full tests directory also covers organization isolation, repeated requests, action concurrency and PostgreSQL persistence. Keep the database disposable and use synthetic data.

All 158 focused cases passed. Each Python environment passed 8,747 tests with one existing Starlette TestClient warning. Dependency checks passed and all six production switches remained off. The PostgreSQL migration cycle and backup restore passed and the disposable server stopped. A six-turn synthetic session exercises a correction, a switch to Hindi, a stale fee, a complaint and a human request through the generation service.

## Native-speaker review

Open [the offline review page](day-86-review.html) in a browser. Rate the 12 authored examples for everyday wording and tone. Download the review before closing the page. Keep reviews outside version control. Seek independent Andhra and Telangana feedback and record where reviewers disagree. Text ratings do not count as voice ratings.

## Limits and remaining review

- Phrase matching can miss paraphrases. Price matching is heuristic. It can miss unfamiliar wording, short unmarked figures or written amounts. Mixed prices and unrelated large numbers may lead to conservative fallbacks.
- Review naturalness, empathy, regional phrasing and appropriate humor with native speakers before approving customer-facing behavior. Mock responses do not establish live model quality.
- Day 85 speech recognition, latency, licensing and listening review remain separate. Keep production voice, model calls and retention workers disabled.
