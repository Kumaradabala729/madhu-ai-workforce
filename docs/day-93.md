# Day 93 — Everyday Telugu and mixed-language enquiries

The existing opt-in resolver recognizes 22 additional complete questions. Ten request fees, six ask about a schedule and six ask about duration. The examples cover common colloquial and Telugu-English wording. No accent, location or personal characteristic is inferred from the spelling.

| Customer wording | Retrieval with a confirmed Python subject |
|---|---|
| ఫీజు ఎంత పడుతుందండి? | Python course fee |
| ఫీజు ఎంత అయితది? | Python course fee |
| next batch ఎప్పుడండి? | Python course schedule |
| బ్యాచ్ ఎప్పుడు స్టార్ట్ అయితది? | Python course schedule |
| course enni months? | Python course duration |
| కోర్సు ఎన్నాళ్లు ఉంటుంది? | Python course duration |

Each question is checked with a current course, a previously confirmed course and no subject. Without a valid subject, ask for the course. Preserve the customer text for the existing action, discount and response validation checks. Keep organization lookup and the exact course filters in place. Text recognition alone cannot establish regional speech quality.

The tests are in `tests/test_day93_95_conversation.py`. See [Day 95](day-95.md) for integrated checks.
