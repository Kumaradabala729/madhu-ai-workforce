# Day 94 — Conversational tone and recovery

The opt-in customer guidance path handles 18 reviewed Telugu turns covering AI identity, misunderstandings, worries, pauses in the conversation, refusal, acknowledgment and budget concerns. Additional variants of requests for staff use the existing human assistance reply. No real transfer, sale, callback or payment is performed. Responses are short and ask at most one question. A request to stop ends the conversational reply. It does not change account or contact preferences.

The model prompt encourages short sentences, familiar English course names, no staged breathing or forced accents and a brief acknowledgment of corrections. Two additional playful openings follow the existing greeting-only rule. A previous complaint, unresolved business question or a longer mixed request excludes these examples. Ordinary customer concerns receive no teasing or sarcastic guidance.

Examples from the reviewed path include “నేను అడిగింది అది కాదు” to acknowledge a misunderstanding, “ఇప్పుడు మాట్లాడలేను” to pause without a pitch and “మీరు మనిషా?” to identify the assistant as AI.

Mock-provider tests check reviewed responses and prompt behavior. Production generation is disabled. These tests cannot demonstrate live model expressiveness or replace listener approval.
