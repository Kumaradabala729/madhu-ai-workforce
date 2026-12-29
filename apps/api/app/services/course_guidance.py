"""Bounded customer guidance for the existing opt-in conversation path.

Only reviewed whole turns select these replies. No model calls, writes, or
booking authority. Course names and skill labels come from fixed vocabulary.
"""
from collections.abc import Sequence

from app.schemas.llm import LLMMessage
from app.services.knowledge_retrieval import KnowledgeRetrievalResult, normalize_text


def _turn(text: str) -> str:
    return normalize_text(text).rstrip("?.!।").strip()


# Customer goals select a search term, never a course or an assumed price.
_GOALS = {
    "SQL": ("i want to learn sql", "sql నేర్చుకోవాలి", "నాకు sql నేర్చుకోవాలి",
            "ఎస్క్యూఎల్ నేర్చుకోవాలి", "मुझे sql सीखना है"),
    "Excel": ("i want to learn excel", "excel నేర్చుకోవాలి", "ఎక్సెల్ నేర్చుకోవాలి",
              "मुझे एक्सेल सीखना है"),
    "web development": ("i want to learn web development", "వెబ్ డెవలప్మెంట్ నేర్చుకోవాలి",
                        "web development నేర్చుకోవాలి", "मुझे वेब डेवलपमेंट सीखना है"),
    "programming basics": ("i want to learn coding from scratch", "కోడింగ్ మొదటి నుంచి నేర్చుకోవాలి",
                           "నాకు కోడింగ్ రాదు నేర్చుకోవాలి", "मुझे शुरू से कोडिंग सीखनी है"),
}
_SKILLS = {_turn(phrase): skill for skill, phrases in _GOALS.items() for phrase in phrases}
_COURSES = ("Python", "Java", "Data Analytics", "Data Science", "Web Development",
            "Full Stack Development", "Business Analytics", "SQL", "Excel")
_TITLES = {normalize_text(name + suffix): name for name in _COURSES
           for suffix in ("", " Course", " Course Syllabus", " Syllabus")}


def goal_skill(text: str) -> str | None:
    return _SKILLS.get(_turn(text))


def _matches(skill: str, references: Sequence[KnowledgeRetrievalResult]) -> list[str]:
    """Accept explicit coverage in a single active course reference per title.

    Mixed, negative, partial and conflicting descriptions cannot authorize a
    suggestion. A second record for the same subject needs human review.
    """
    grouped: dict[str, list[str]] = {}
    if len({r.organization_id for r in references}) != 1:
        return []
    for entry in references:
        course = _TITLES.get(normalize_text(entry.title))
        if course and entry.category == "course":
            grouped.setdefault(course, []).append(normalize_text(entry.content).rstrip(".।"))
    matches = []
    for course, descriptions in grouped.items():
        if len(descriptions) != 1:
            continue
        content = descriptions[0]
        allowed = {
            f"this course covers {skill}", f"{course} covers {skill}",
            f"this course teaches {skill}", f"{course} course covers {skill}",
            f"ఈ కోర్సులో {skill} నేర్పిస్తారు", f"इस कोर्स में {skill} सिखाया जाता है",
        }
        if content in {normalize_text(sentence) for sentence in allowed}:
            matches.append(course)
    return matches


def _reply(language: str, te: str, hi: str, en: str) -> str:
    return {"te": te, "hi": hi}.get(language, en)


_GOAL_QUESTIONS = {
    "which course should i choose", "recommend a course", "which course is best for me",
    "ఏ కోర్సు తీసుకోవాలి", "నాకు ఏ కోర్సు బాగుంటుంది", "ఏ కోర్సు నేర్చుకోవాలి",
    "मेरे लिए कौन सा कोर्स अच्छा है", "कौन सा कोर्स चुनूं",
}
_BUDGET = {
    "the fee is too high", "too expensive", "i can't afford it",
    "ఫీజు ఎక్కువగా ఉంది", "ఫీజు చాలా ఎక్కువ", "ఫీజు ఎక్కువ అండి",
    "ఫీజు కొంచెం తగ్గించగలరా", "నా బడ్జెట్ దాటుతోంది", "फीस बहुत ज्यादा है", "फीस बहुत ज़्यादा है",
}
_INSTALLMENTS = {
    "వాయిదాల్లో కట్టొచ్చా అండి", "వాయిదాలు ఉన్నాయా", "emi లో కట్టొచ్చా",
    "ఈఎంఐ కుదురుతుందా", "installments లో కట్టొచ్చా", "emi option ఉందా",
    "can i pay in installments", "is emi available", "emi ఉందా", "ఈఎంఐ ఉందా",
    "వాయిదాల్లో కట్టొచ్చా", "क्या मैं किस्तों में दे सकता हूँ", "ईएमआई है",
}
_TIME = {
    "i need time to decide", "i need time to think", "ఆలోచించి చెప్తాను",
    "కొంచెం టైమ్ కావాలి", "सोचकर बताऊंगा", "सोचकर बताऊंगी",
}
_DECLINE = {"not interested", "i am not interested", "వద్దు", "నాకు ఆసక్తి లేదు",
            "వద్దు నాకు ఆసక్తి లేదు", "मुझे दिलचस्पी नहीं है"}
_DEMO = {"i want a demo", "can i attend a demo", "డెమో కావాలి", "డెమో క్లాస్ కావాలి",
         "నాకు డెమో క్లాస్ కావాలి", "मुझे डेमो चाहिए", "डेमो क्लास चाहिए"}
_DEMO_TIMES = {"morning", "evening", "tomorrow morning", "tomorrow evening",
               "ఉదయం", "సాయంత్రం", "రేపు ఉదయం", "రేపు సాయంత్రం", "सुबह", "शाम", "कल शाम"}
_HANDOFF = {"please connect me to a person", "i want to speak to staff",
            "మనిషితో మాట్లాడాలి", "మీ మేనేజర్ తో మాట్లాడాలి", "స్టాఫ్ కి కనెక్ట్ చేయండి",
            "మీ టీమ్ తో మాట్లాడాలి", "మీ టీమ్‌తో మాట్లాడాలి", "మీ టీంతో మాట్లాడాలి",
            "మీ బృందంతో మాట్లాడాలి", "ఆఫీసులో ఎవరితోనైనా మాట్లాడాలి", "किसी कर्मचारी से बात करनी है"}


# Reviewed Telugu turns only. These never supply an amount or promise an action.
_TELUGU_REPLIES = {
    "మీరు ఎవరు": "నేను ఏఐ సహాయకురాలిని. మీకు ఏం తెలుసుకోవాలండి?",
    "నాకు కోడింగ్ కొత్త అండి": "పరవాలేదండి. మీరు ఏం నేర్చుకోవాలనుకుంటున్నారు?",
    "నాకు coding కొత్త": "పరవాలేదండి. ఏం నేర్చుకోవాలనుకుంటున్నారు?",
    "వినిపించలేదు": "క్షమించండి. ఏ విషయం మళ్లీ చెప్పమంటారు?",
    "నాకు కోపంగా ఉంది": "మీకు ఇబ్బంది కలిగినందుకు క్షమించండి. ఏం జరిగిందో చెప్తారా?",
    "ఎవరూ స్పందించలేదు": "మీరింతసేపు ఎదురుచూడాల్సి వచ్చినందుకు క్షమించండి. ఏ విషయం గురించి సంప్రదించారు?",
    "రిఫండ్ ఎప్పుడొస్తుంది": "రిఫండ్ ఎప్పుడొస్తుందో నేను నిర్ధారించలేనండి. ఆఫీసులో అడిగి తెలుసుకోవాలి.",
    "అదనపు ఛార్జీలు ఉంటాయా": "అదనపు ఛార్జీల వివరాలు నా దగ్గర లేవండి. కట్టే ముందు మొత్తం ఖర్చు అడిగి తెలుసుకోండి.",
    "రేపు కాల్ చేస్తారా": "ఇక్కడి నుంచి కాల్ ఏర్పాటు చేయలేనండి. మీకు వీలైనప్పుడు ఆఫీసుని సంప్రదించండి.",
    "డెమో బుక్ అయిందా": "బుకింగ్ అయిందో లేదో నేను నిర్ధారించలేను. ఆఫీసులో చెక్ చేసుకోవాలి.",
    "వద్దండి": "సరేనండి, ఇక్కడితో ఆపేద్దాం.",
    "ఇక చాలు": "సరేనండి, ఆపేస్తాను.",
    "మళ్లీ కాల్ చేయకండి": "సరేనండి, ఇక్కడితో ఆపేస్తాను.",
    "ఇంక కాల్ చేయొద్దు": "సరేనండి, ఇక్కడితో ఆపేస్తాను.",
    "మీరు మనిషా": "నేను ఏఐ సహాయకురాలిని. మీకు ఏం తెలుసుకోవాలండి?",
    "నువ్వు ఏఐవా": "అవునండి, నేను ఏఐ సహాయకురాలిని. ఏం అడగాలనుకుంటున్నారు?",
    "మీరు నిజంగా మనిషేనా": "నేను ఏఐ సహాయకురాలిని. మీకు ఎలా సహాయం చేయగలను?",
    "ఎన్నిసార్లు చెప్పాలి": "క్షమించండి, మళ్లీ మళ్లీ అడిగాను. ఏ విషయం తప్పుగా అర్థం చేసుకున్నానో చెప్తారా?",
    "నేను అడిగింది అది కాదు": "క్షమించండి, మీ మాట తప్పుగా అర్థం చేసుకున్నాను. మీరు ఏ విషయం గురించి అడిగారు?",
    "అలా కాదు అండి": "సరేనండి, నేను తప్పుగా అర్థం చేసుకున్నాను. మీరు చెప్పండి.",
    "నాకు టెన్షన్ గా ఉంది": "అర్థమవుతోందండి. తొందరేమీ లేదు. ఏ విషయం గురించి ఆందోళనగా ఉంది?",
    "నాకు కొంచెం భయంగా ఉంది": "పరవాలేదండి, నెమ్మదిగా మాట్లాడుకుందాం. ఏ విషయం గురించి భయంగా ఉంది?",
    "నేను ఇప్పుడు బిజీగా ఉన్నాను": "సరేనండి. మీకు వీలైనప్పుడు మాట్లాడుకుందాం.",
    "ఇప్పుడు మాట్లాడలేను": "సరేనండి, ఇక్కడితో ఆపేద్దాం.",
    "ఇగ వద్దు": "సరేనండి, ఇక్కడితో ఆపేద్దాం.",
    "దయచేసి ఆపండి": "సరేనండి, ఆపేస్తాను.",
    "సరేనండి": "సరేనండి.",
    "అర్థమైందండి": "సరేనండి.",
    "చాలా థాంక్స్": "పరవాలేదండి, సంతోషం.",
    "కాస్త ఆలోచించి చెప్తా": "తప్పకుండా, తీరిగ్గా ఆలోచించండి.",
    "ఫీజు ఎక్కువైతది": "అర్థమైందండి. బడ్జెట్ దాటితే ఇబ్బందే. వాయిదాల వివరాలు మా బృందాన్ని అడగొచ్చు.",
    "ఫీజు నా బడ్జెట్ లో లేదు": "అర్థమైందండి. తొందరపడి నిర్ణయం తీసుకోవాల్సిన అవసరం లేదు.",
}


def customer_guidance(
    message: str,
    language: str,
    history: Sequence[LLMMessage],
    references: Sequence[KnowledgeRetrievalResult],
) -> str | None:
    """Give a bounded response, or defer to the existing conversation service."""
    text = _turn(message)
    if language == "te" and text in _TELUGU_REPLIES:
        return _TELUGU_REPLIES[text]
    if language == "te" and text in {
        "ఒకేసారి అంత కట్టడం కష్టం అండి", "ఒకేసారి అంత కట్టడం కష్టం", "ఒక్కేసారి అంత కట్టడం కష్టమండి",
        "ఒకేసారి అంత కట్టలేను", "ఒకేసారి చెల్లించడం కష్టం", "మొత్తం ఒకేసారి కట్టలేను",
    }:
        return "అర్థమైందండి. ఒకేసారి అంత కట్టడం కష్టమే. వాయిదాల్లో కట్టొచ్చో లేదో మా టీమ్‌ని అడగాలి."
    skill = goal_skill(message)
    if skill:
        courses = _matches(skill, references)
        if not courses:
            return _reply(language,
                f"{skill} ఏ కోర్సులో నేర్పిస్తారో నా దగ్గర ఖచ్చితమైన సమాచారం లేదండి. మా బృందాన్ని అడిగి తెలుసుకోవచ్చు.",
                f"{skill} किस कोर्स में सिखाया जाता है, इसकी पुष्टि मेरे पास नहीं है। हमारी टीम से पूछ सकते हैं।",
                f"I can’t verify which course covers {skill}. The institute team can check the syllabus.")
        if len(courses) > 1:
            first, second = courses[:2]
            return _reply(language,
                f"{first}, {second} రెండింట్లోనూ {skill} నేర్పిస్తారు. ఏ కోర్సు వివరాలు కావాలండి?",
                f"{first} और {second} दोनों में {skill} सिखाया जाता है। किस कोर्स की जानकारी चाहिए?",
                f"Both {first} and {second} cover {skill}. Which course would you like to discuss?")
        course = courses[0]
        return _reply(language,
            f"{skill} నేర్చుకోవాలంటే {course} కోర్సు చూడొచ్చండి. అందులో {skill} నేర్పిస్తారు. ఫీజు తెలుసుకోవాలా, క్లాస్ టైమింగ్స్ కావాలా?",
            f"आप {course} पर विचार कर सकते हैं। उसमें {skill} सिखाया जाता है। फीस जाननी है या क्लास का समय?",
            f"Consider {course}. Its syllabus covers {skill}. Would you like the fee or class timings?")
    if text in _GOAL_QUESTIONS:
        return _reply(language, "మీరు ఏం నేర్చుకోవాలనుకుంటున్నారండి?",
                      "आप क्या सीखना चाहते हैं?", "What would you like to learn?")
    if text in _BUDGET:
        return _reply(language,
            "అర్థమైందండి. బడ్జెట్ దాటితే ఇబ్బందే. వాయిదాల అవకాశం ఉందేమో మా బృందాన్ని అడగాలనుకుంటున్నారా?",
            "समझ सकती हूँ, बजट का ध्यान रखना ज़रूरी है। क्या आप टीम से किस्तों के बारे में पूछना चाहेंगे?",
            "I understand. Staying within budget matters. Would you like to ask the team about installment options?")
    if text in _INSTALLMENTS:
        return _reply(language,
            "వాయిదాల వివరాలు నేను నిర్ధారించలేనండి. మొత్తం ఖర్చు, అదనపు ఛార్జీల గురించి కూడా మా బృందాన్ని అడగండి.",
            "मैं किस्तों की पुष्टि नहीं कर सकती। टीम से कुल खर्च और अतिरिक्त शुल्क भी पूछ लें।",
            "I can’t confirm an installment plan. Please check the total cost and any extra charges with the team.")
    if text in _TIME:
        return _reply(language, "సరేనండి, తీరిగ్గా ఆలోచించండి. సందేహముంటే అడగండి.",
                      "ज़रूर, आराम से सोच लीजिए।", "Of course. Take your time to decide.")
    if text in _DECLINE:
        return _reply(language, "సరేనండి. మీ సమయానికి ధన్యవాదాలు.", "ठीक है, आपके समय के लिए धन्यवाद।",
                      "Understood. Thank you for your time.")
    if text in _DEMO:
        return _reply(language,
            "డెమోకి మీకు ఏ సమయం వీలవుతుందండి? ఖాళీ ఉందో లేదో మా బృందం చెప్పాలి.",
            "डेमो के लिए कौन सा समय ठीक रहेगा? उपलब्धता हमारी टीम ही बता सकती है।",
            "What time would suit you for a demo? The team will need to check availability.")
    if text in _DEMO_TIMES:
        prior = next((_turn(item.content) for item in reversed(history) if item.role == "user"), "")
        if prior in _DEMO:
            return _reply(language,
                "సరేనండి. ఆ సమయానికి డెమో ఉందో లేదో మా బృందాన్ని అడగండి. ఇంకా బుకింగ్ కాలేదు.",
                "उस समय की उपलब्धता टीम से पूछ लें। अभी बुकिंग नहीं हुई है।",
                "Please check that time with the team. No demo has been booked.")
    if text in _HANDOFF:
        return _reply(language,
            "నేను ఏఐ సహాయకురాలిని. ఇక్కడి నుంచి కాల్ కలపలేనండి. దయచేసి ఆఫీసుని నేరుగా సంప్రదించండి.",
            "मैं एआई सहायक हूँ। मैं यहाँ से कॉल नहीं जोड़ सकती। कृपया सीधे संस्थान से संपर्क करें।",
            "I’m an AI assistant. I can’t transfer a call here. Please contact the institute team directly.")
    return None
