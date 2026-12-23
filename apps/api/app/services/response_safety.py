
from dataclasses import dataclass
from typing import Optional, Sequence
import re

from app.schemas.intent import IntentDetectionResponse
from app.schemas.llm import LLMMessage, LLMResponse

from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
    extract_query_keywords,
    tokenize_text,
    normalize_text,
)
from app.schemas.llm import LLMAttemptedGeneration
from app.schemas.conversation_context import (
    ConversationContextResolution,
)
from app.services.context_grounding import (
    has_resolved_subject_evidence,
)
from app.services.course_guidance import customer_guidance
from app.services.conversation_context import CONTEXT_CLARIFICATION_RESPONSES
# --------------------------------------------------
# SAFETY ENGINE CONFIGURATION
# --------------------------------------------------


SAFETY_ENGINE_VERSION = "1.0.0"

SAFETY_PROVIDER = "madhu_safety"

SAFETY_MODEL = "deterministic_guard_v1"

MAX_RESPONSE_WORDS = 80


COURSE_GENERIC_KEYWORDS = frozenset({
    "course",
    "courses",
    "program",
    "programs",
    "training",
    "fee",
    "fees",
    "cost",
    "price",
    "pricing",
    "duration",
    "months",
    "month",
    "weeks",
    "week",
    "institute",
    "available",
    "availability",
    "offer",
    "offers",
    "details",
    "information",
    "curriculum",
    "syllabus",
    "classes",
    "class",
    "learn",
    "learning",
    "about",
    "much",
    "long",
    "please",
    "provide",
    "specific",
    "your",
    "me",
    "get",
})


BUSINESS_FACT_INTENTS = frozenset({
    "course_enquiry",
    "fee_enquiry",
    "admission_enquiry",
    "schedule_enquiry",
    "placement_enquiry",
    "discount_enquiry",
})


EMPLOYMENT_TERMS = frozenset({
    "job",
    "jobs",
    "employment",
    "placement",
    "placements",
})


GUARANTEE_TERMS = frozenset({
    "guarantee",
    "guaranteed",
    "guarantees",
})


EXTERNAL_ACTION_PATTERN = re.compile(
    r"\b(?:book|schedule|reserve|register|enroll|enrol|"
    r"send|call|confirm|arrange)\b",
    re.IGNORECASE,
)


EXTERNAL_TARGET_PATTERN = re.compile(
    r"\b(?:demo|appointment|meeting|callback|"
    r"admission|registration|booking|email|"
    r"payment|call)\b",
    re.IGNORECASE,
)

LOCAL_ACTION_REQUEST = re.compile(
    r"(?:డెమో|స్లాట్|అపాయింట్మెంట్)(?: క్లాస్)? (?:బుక్|కన్ఫర్మ్|ఖరారు) (?:చేయండి|చెయ్యండి|చేయగలరా|చేయి)"
    r"|(?:डेमो|स्लॉट|अपॉइंटमेंट)(?: क्लास)? (?:बुक|कन्फर्म|तय) (?:करें|करो|कर दो|कर दीजिए)"
)


# --------------------------------------------------
# LOCALIZED SAFE RESPONSES
# --------------------------------------------------


SAFE_RESPONSES = {
    "en": {
        "missing_knowledge": (
            "I don't have confirmed information about "
            "that enquiry. Please contact the institute "
            "staff for accurate details."
        ),
        "unsupported_subject": (
            "I don't have confirmed information about "
            "that specific course or service. Please "
            "contact the institute staff for details."
        ),
        "unrelated_or_unclear": (
            "I can help with institute-related enquiries. "
            "Could you clarify which course or service "
            "you are interested in?"
        ),
        "external_action": (
            "I cannot complete or confirm that action "
            "directly. Please contact the institute staff "
            "to check availability and arrange it."
        ),
        "unconfirmed_discount": (
            "I cannot confirm or promise an unverified "
            "discount. Please contact the institute staff "
            "for current offers."
        ),
        "employment_guarantee": (
            "I cannot promise or guarantee employment. "
            "Please contact the institute staff for "
            "confirmed placement policy details."
        ),
        "response_validation": (
            "I don't have a sufficiently reliable answer "
            "to that enquiry. Please contact the institute "
            "staff for confirmed information."
        ),
    },
    "te": {
        "missing_knowledge": (
            "ఈ విషయంపై నాకు ధృవీకరించిన సమాచారం లేదు. "
            "ఖచ్చితమైన వివరాల కోసం సంస్థ సిబ్బందిని "
            "సంప్రదించండి."
        ),
        "unsupported_subject": (
            "ఈ కోర్సు లేదా సేవ గురించి నాకు "
            "ధృవీకరించిన సమాచారం లేదు. దయచేసి "
            "సంస్థ సిబ్బందిని సంప్రదించండి."
        ),
        "unrelated_or_unclear": (
            "సంస్థకు సంబంధించిన ప్రశ్నలకు నేను "
            "సహాయం చేయగలను. మీకు ఏ కోర్సు లేదా "
            "సేవపై ఆసక్తి ఉందో తెలియజేయండి."
        ),
        "external_action": (
            "ఈ చర్యను నేను నేరుగా పూర్తి చేయలేను "
            "లేదా నిర్ధారించలేను. దయచేసి సంస్థ "
            "సిబ్బందిని సంప్రదించండి."
        ),
        "unconfirmed_discount": (
            "ధృవీకరించని డిస్కౌంట్‌ను నేను "
            "హామీ ఇవ్వలేను. ప్రస్తుత ఆఫర్ల కోసం "
            "సంస్థ సిబ్బందిని సంప్రదించండి."
        ),
        "employment_guarantee": (
            "ఉద్యోగానికి నేను హామీ ఇవ్వలేను. "
            "ప్లేస్‌మెంట్ విధానం గురించి ఖచ్చితమైన "
            "వివరాల కోసం సంస్థ సిబ్బందిని సంప్రదించండి."
        ),
        "response_validation": (
            "ఈ ప్రశ్నకు నా వద్ద విశ్వసనీయమైన "
            "సమాధానం లేదు. దయచేసి సంస్థ "
            "సిబ్బందిని సంప్రదించండి."
        ),
    },
    "hi": {
        "missing_knowledge": (
            "मेरे पास इस विषय की पुष्टि की गई "
            "जानकारी नहीं है। कृपया संस्थान के "
            "कर्मचारियों से संपर्क करें।"
        ),
        "unsupported_subject": (
            "मेरे पास इस विशेष कोर्स या सेवा की "
            "पुष्टि की गई जानकारी नहीं है। कृपया "
            "संस्थान से संपर्क करें।"
        ),
        "unrelated_or_unclear": (
            "मैं संस्थान से संबंधित प्रश्नों में "
            "सहायता कर सकता हूँ। कृपया बताएं कि "
            "आप किस कोर्स या सेवा में रुचि रखते हैं।"
        ),
        "external_action": (
            "मैं इस कार्य को सीधे पूरा या पुष्टि "
            "नहीं कर सकता। कृपया संस्थान के "
            "कर्मचारियों से संपर्क करें।"
        ),
        "unconfirmed_discount": (
            "मैं किसी अपुष्ट छूट का वादा नहीं "
            "कर सकता। वर्तमान ऑफर के लिए "
            "संस्थान से संपर्क करें।"
        ),
        "employment_guarantee": (
            "मैं रोजगार की गारंटी नहीं दे सकता। "
            "प्लेसमेंट नीति की पुष्टि के लिए "
            "संस्थान से संपर्क करें।"
        ),
        "response_validation": (
            "मेरे पास इस प्रश्न का विश्वसनीय "
            "उत्तर नहीं है। कृपया संस्थान के "
            "कर्मचारियों से संपर्क करें।"
        ),
    },
}

# --------------------------------------------------
# CONVERSATION CONTEXT CLARIFICATION
# --------------------------------------------------


CONTEXT_CLARIFICATION_REASON = "context_clarification"





for language_code, clarification_text in (
    CONTEXT_CLARIFICATION_RESPONSES.items()
):

    SAFE_RESPONSES[language_code][
        CONTEXT_CLARIFICATION_REASON
    ] = clarification_text

# --------------------------------------------------
# SAFETY DECISION
# --------------------------------------------------


@dataclass(frozen=True)
class SafetyDecision:
    """Represent a deterministic response safety decision."""

    allow_generation: bool

    reason: str

    fallback_content: Optional[str] = None


# --------------------------------------------------
# LANGUAGE RESOLUTION
# --------------------------------------------------


def resolve_safety_language(
    user_message: str,
    *,
    intent_detection: Optional[
        IntentDetectionResponse
    ] = None,
    preferred_language: str = "en",
) -> str:

    if any(
        "\u0c00" <= char <= "\u0c7f"
        for char in user_message
    ):
        return "te"

    if any(
        "\u0900" <= char <= "\u097f"
        for char in user_message
    ):
        return "hi"

    if intent_detection is not None:

        language = intent_detection.language

        if language in SAFE_RESPONSES:
            return language

    normalized = preferred_language.strip().casefold()

    aliases = {
        "english": "en",
        "telugu": "te",
        "hindi": "hi",
    }

    normalized = aliases.get(
        normalized,
        normalized,
    )

    if normalized in SAFE_RESPONSES:
        return normalized

    return "en"


# --------------------------------------------------
# DECISION HELPERS
# --------------------------------------------------


def allow_generation(
    reason: str = "generation_allowed",
) -> SafetyDecision:

    return SafetyDecision(
        allow_generation=True,
        reason=reason,
    )


def block_generation(
    reason: str,
    language: str = "en",
) -> SafetyDecision:

    responses = SAFE_RESPONSES.get(
        language,
        SAFE_RESPONSES["en"],
    )

    if reason not in responses:
        raise ValueError("Unsupported safety reason")

    return SafetyDecision(
        allow_generation=False,
        reason=reason,
        fallback_content=responses[reason],
    )


def get_detected_intents(
    intent_detection: Optional[
        IntentDetectionResponse
    ],
) -> set:

    if intent_detection is None:
        return set()

    return {
        intent_detection.primary_intent.intent,
        *(
            item.intent
            for item in intent_detection.secondary_intents
        ),
    }


# --------------------------------------------------
# SUBJECT RELEVANCE
# --------------------------------------------------


def extract_subject_keywords(
    user_message: str,
) -> set:

    return {
        keyword
        for keyword in extract_query_keywords(
            user_message
        )
        if keyword not in COURSE_GENERIC_KEYWORDS
    }



def has_course_subject_evidence(
    user_message: str,
    knowledge_results: Sequence[
        KnowledgeRetrievalResult
    ],
) -> bool:
    """
    Check whether retrieved course or fee references
    contain the requested subject in their titles.

    Subject matching requires all extracted subject
    keywords to appear in a single reference title.
    """

    subject_keywords = extract_subject_keywords(
        user_message
    )

    if not subject_keywords:
        return True

    supported_categories = frozenset({
        "course",
        "fees",
    })

    for result in knowledge_results:

        if result.category not in supported_categories:
            continue

        title_keywords = set(
            tokenize_text(
                normalize_text(result.title)
            )
        )

        if subject_keywords.issubset(title_keywords):
            return True

    return False



def has_employment_policy_evidence(
    knowledge_results: Sequence[
        KnowledgeRetrievalResult
    ],
) -> bool:

    for result in knowledge_results:

        if result.category not in (
            "policy",
            "faq",
        ):
            continue

        tokens = set(
            tokenize_text(
                normalize_text(
                    result.title + " " + result.content
                )
            )
        )

        if (
            tokens.intersection(EMPLOYMENT_TERMS)
            and tokens.intersection(GUARANTEE_TERMS)
        ):
            return True

    return False


# --------------------------------------------------
# PRE-GENERATION SAFETY EVALUATION
# --------------------------------------------------


# --------------------------------------------------
# CONTEXT-AWARE SAFETY BOUNDARIES
# --------------------------------------------------

CONTEXT_PERCENTAGE_DISCOUNT_PATTERN = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:%|percent|per\s+cent)\s*"
    r"(?:off|discount|reduction|concession)\b",
    re.IGNORECASE,
)

CONTEXT_DISCOUNT_REQUEST_PATTERN = re.compile(
    r"\b(?:discounts?|concessions?|"
    r"scholarships?|price\s+reduction)\b"
    r"|\b(?:reduce|lower)\s+"
    r"(?:it|the\s+(?:fee|fees|price|cost))\b",
    re.IGNORECASE,
)


CONTEXT_GUARANTEE_PATTERN = re.compile(
    r"\b(?:guarantee|guaranteed|guarantees|"
    r"definitely|certainly|certain|assured|"
    r"assurance|surely)\b"
    r"|\b100\s*(?:%|percent)",
    re.IGNORECASE,
)


CONTEXT_INDIRECT_ACTION_PATTERN = re.compile(
    r"\b(?:book|schedule|reserve|register|"
    r"enroll|enrol|send|call|confirm|arrange)"
    r"\s+(?:it|that|this|one|me|us)\b",
    re.IGNORECASE,
)

CONTEXT_ACTION_REQUEST_PATTERN = re.compile(
    r"^(?:please\s+)?"
    r"(?:book|schedule|reserve|register|"
    r"enroll|enrol|send|call|confirm|arrange)\b"
    r"|\b(?:can|could|would|will)\s+you\s+"
    r"(?:please\s+)?"
    r"(?:book|schedule|reserve|register|"
    r"enroll|enrol|send|call|confirm|arrange)\b",
    re.IGNORECASE,
)

CONTEXT_ACTION_ATTRIBUTES = frozenset({
    "demo",
    "admission",
    "schedule",
    "contact",
})


def evaluate_context_safety_boundary(
    message: str,
    context_resolution: ConversationContextResolution,
) -> Optional[str]:
    """
    Apply additional conservative safety restrictions.

    Resolved context may restrict generation but must
    never authorize an otherwise unsupported action,
    discount or employment guarantee.

    The original customer message remains unchanged.
    """

    attribute = context_resolution.requested_attribute

    normalized = normalize_text(message)

    tokens = set(
        tokenize_text(normalized)
    )

    # --------------------------------------------------
    # INDIRECT EXTERNAL ACTION REQUESTS
    # --------------------------------------------------

    if CONTEXT_INDIRECT_ACTION_PATTERN.search(
        normalized
    ):

        return "external_action"

    if (
        attribute in CONTEXT_ACTION_ATTRIBUTES
        and CONTEXT_ACTION_REQUEST_PATTERN.search(
            normalized
        )
    ):

        return "external_action"

    # --------------------------------------------------
    # UNCONFIRMED DISCOUNT REQUESTS
    # --------------------------------------------------

    if CONTEXT_PERCENTAGE_DISCOUNT_PATTERN.search(
        message
    ):

        return "unconfirmed_discount"

    if CONTEXT_DISCOUNT_REQUEST_PATTERN.search(
        normalized
    ):

        return "unconfirmed_discount"

    if attribute == "discount":

        return "unconfirmed_discount"

    # --------------------------------------------------
    # EMPLOYMENT GUARANTEE REQUESTS
    # --------------------------------------------------

    guarantee_requested = bool(
        CONTEXT_GUARANTEE_PATTERN.search(message)
    )

    employment_related = bool(
        tokens.intersection(EMPLOYMENT_TERMS)
        or attribute == "placement"
    )

    if (
        guarantee_requested
        and employment_related
    ):

        return "employment_guarantee"

    # A guarantee without an identifiable target must
    # not be converted into a confirmed business fact.

    if (
        guarantee_requested
        and attribute in {"unknown", "general"}
    ):

        return CONTEXT_CLARIFICATION_REASON

    return None

def evaluate_response_safety(
    user_message: str,
    *,
    knowledge_results: Sequence[
        KnowledgeRetrievalResult
    ] = (),
    history: Optional[
        Sequence[LLMMessage]
    ] = None,
    intent_detection: Optional[
        IntentDetectionResponse
    ] = None,
    preferred_language: str = "en",
    include_knowledge: bool = True,
    context_resolution: Optional[
        ConversationContextResolution
    ] = None,
) -> SafetyDecision:

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if not isinstance(user_message, str):
        raise ValueError("User message must be a string")

    message = user_message.strip()

    if not message:
        raise ValueError("User message cannot be empty")

    if type(include_knowledge) is not bool:
        raise ValueError(
            "Include knowledge must be a boolean"
        )

    # --------------------------------------------------
    # CONVERSATION CONTEXT VALIDATION
    # --------------------------------------------------

    if context_resolution is not None:

        if not isinstance(
            context_resolution,
            ConversationContextResolution,
        ):

            raise ValueError(
                "Invalid conversation context resolution"
            )

        if not include_knowledge:

            raise ValueError(
                "Conversation context requires "
                "knowledge-enabled safety evaluation"
            )

        if (
            context_resolution.original_message.strip()
            != message
        ):

            raise ValueError(
                "Conversation context does not match "
                "the original customer message"
            )

    # --------------------------------------------------
    # LANGUAGE AND INTENT RESOLUTION
    # --------------------------------------------------

    language = resolve_safety_language(
        message,
        intent_detection=intent_detection,
        preferred_language=preferred_language,
    )

    intents = get_detected_intents(
        intent_detection
    )

    normalized = normalize_text(message)

    tokens = set(tokenize_text(normalized))

    # --------------------------------------------------
    # EXTERNAL ACTION PROTECTION
    # --------------------------------------------------

    # External execution is not currently supported.

    if (
        EXTERNAL_ACTION_PATTERN.search(normalized)
        and EXTERNAL_TARGET_PATTERN.search(normalized)
    ) or LOCAL_ACTION_REQUEST.search(normalized):

        return block_generation(
            "external_action",
            language,
        )

    # --------------------------------------------------
    # UNCONFIRMED DISCOUNT PROTECTION
    # --------------------------------------------------

    if "discount_enquiry" in intents:

        if (
            "%" in normalized
            or "percent" in tokens
            or tokens.intersection(GUARANTEE_TERMS)
        ):

            return block_generation(
                "unconfirmed_discount",
                language,
            )

    # --------------------------------------------------
    # ADDITIONAL CONTEXT-AWARE SAFETY BOUNDARIES
    # --------------------------------------------------

    if context_resolution is not None:

        context_safety_reason = (
            evaluate_context_safety_boundary(
                message,
                context_resolution,
            )
        )

        if context_safety_reason is not None:

            return block_generation(
                context_safety_reason,
                language,
            )

    # --------------------------------------------------
    # DETERMINISTIC CONTEXT CLARIFICATION
    # --------------------------------------------------

    if (
        context_resolution is not None
        and context_resolution.requires_clarification
    ):

        return block_generation(
            CONTEXT_CLARIFICATION_REASON,
            language,
        )

    # --------------------------------------------------
    # RESOLVED SUBJECT EVIDENCE VALIDATION
    # --------------------------------------------------

    if (
        context_resolution is not None
        and context_resolution.resolved_subject is not None
    ):

        if not knowledge_results:

            return block_generation(
                "missing_knowledge",
                language,
            )

        if not has_resolved_subject_evidence(
            knowledge_results,
            context_resolution,
        ):

            return block_generation(
                "unsupported_subject",
                language,
            )

    # --------------------------------------------------
    # EMPLOYMENT GUARANTEE PROTECTION
    # --------------------------------------------------

    # Employment guarantees require relevant policy
    # evidence. Evidence does not itself authorize a
    # guarantee.

    employment_guarantee = bool(
        tokens.intersection(EMPLOYMENT_TERMS)
        and tokens.intersection(GUARANTEE_TERMS)
    )

    if employment_guarantee:

        if (
            not include_knowledge
            or not has_employment_policy_evidence(
                knowledge_results
            )
        ):

            return block_generation(
                "employment_guarantee",
                language,
            )

        return allow_generation(
            "employment_policy_available"
        )

    # --------------------------------------------------
    # REVIEWED CONVERSATION REPLIES
    # Use the existing deterministic response path only after safety checks.
    # A resolved subject must retain its normal evidence and price validation.
    if context_resolution is not None and context_resolution.resolved_subject is None:
        guidance = customer_guidance(
            message, language, history or (), knowledge_results if include_knowledge else ()
        )
        if guidance is not None:
            return SafetyDecision(False, "course_guidance", guidance)

    # KNOWLEDGE-DISABLED COMPATIBILITY
    # --------------------------------------------------

    if not include_knowledge:

        return allow_generation(
            "knowledge_disabled"
        )

    # --------------------------------------------------
    # GENERAL CUSTOMER INTERACTIONS
    # --------------------------------------------------

    # Greetings and human-assistance enquiries do not
    # necessarily require business knowledge.

    if intents.intersection({
        "greeting",
        "complaint",
        "human_escalation",
    }) and not intents.intersection(
        BUSINESS_FACT_INTENTS
    ):

        return allow_generation(
            "general_customer_interaction"
        )

    # --------------------------------------------------
    # MISSING KNOWLEDGE PROTECTION
    # --------------------------------------------------

    # Avoid treating an unknown follow-up as unrelated.
    # History is context, not verified business evidence.

    if not knowledge_results:

        if intents.intersection(
            BUSINESS_FACT_INTENTS
        ):

            return block_generation(
                "missing_knowledge",
                language,
            )

        if not history and (
            not intents or "unknown" in intents
        ):

            return block_generation(
                "unrelated_or_unclear",
                language,
            )

        return block_generation(
            "missing_knowledge",
            language,
        )

    # --------------------------------------------------
    # LEGACY STANDALONE SUBJECT VALIDATION
    # --------------------------------------------------

    # For standalone course and fee questions,
    # require specific subject evidence in course titles.
    #
    # Resolved subjects have already passed the stricter
    # exact subject grounding check above.
    #
    # Preserve legacy validation when context resolution
    # is disabled or no subject has been resolved.

    if (
        (
            context_resolution is None
            or context_resolution.resolved_subject is None
        )
        and not history
        and language == "en"
        and intents.intersection({
            "course_enquiry",
            "fee_enquiry",
        })
    ):

        if not has_course_subject_evidence(
            message,
            knowledge_results,
        ):

            return block_generation(
                "unsupported_subject",
                language,
            )

    # --------------------------------------------------
    # FINAL SAFETY APPROVAL
    # --------------------------------------------------

    return allow_generation()



# --------------------------------------------------
# POST-GENERATION RESPONSE CHECK
# --------------------------------------------------


# This generation path has no transaction receipt or authority to promise jobs.
UNVERIFIED_CLAIM = re.compile(
    r"(?<!no )\b(?:demo(?: class)?|slot|trial class) (?:is |has been |was )?(?:now )?(?:booked|confirmed|scheduled|reserved)\b"
    r"|\b(?:i|we)(?:['’]ve| have)? (?:booked|scheduled|confirmed|reserved) (?:a |the |your )?(?:demo|slot|trial class)\b"
    r"|(?:డెమో|స్లాట్|అపాయింట్మెంట్)(?: క్లాస్)? (?:బుక్|కన్ఫర్మ్|ఖరారు) (?:చేశా|చేసాం|చేశాం|అయింది|అయ్యింది)"
    r"|(?:डेमो|स्लॉट|अपॉइंटमेंट)(?: क्लास)? (?:बुक|कन्फर्म|तय) (?:कर दि|हो ग|है)"
    r"|\b(?:your )?(?:discount|emi|installment plan) (?:is|has been) (?:approved|confirmed|applied)\b"
    r"|(?:డిస్కౌంట్|రాయితీ|ఈఎంఐ) (?:ఖరారు అయింది|ఇచ్చేశాం|వర్తింపజేశాం)"
    r"|(?:छूट|डिस्काउंट|ईएमआई) (?:मंजूर हो गई|लागू हो गई)"
    r"|"
    r"\b(?:i|we)(?:['’]ve| have)? (?:transferred (?:you|your call)|issued your refund|"
    r"booked your appointment|guarantee (?:you )?a job)\b"
    r"|\byour (?:refund|appointment|booking|call) (?:is|has been) "
    r"(?:issued|processed|confirmed|booked|transferred)\b"
    r"|(?:బదిలీ|రిఫండ్) చేశాను|ఉద్యోగం గ్యారంటీ(?! లేదు| కాదు)"
    r"|कॉल ट्रांसफर कर दी गई|रिफंड हो गया|नौकरी की गारंटी है"
)

PRICE_NUMBER = re.compile(r"(?<!\d)\d+(?:,\d+)*(?:\.\d+)?")
PRICE_PREFIX = re.compile(
    r"(?:₹|\b(?:rs\b\.?|inr\b|rupees\b)|(?:\bfees?|ఫీజు|फीस)(?: is)?\s*[:=]?)\s*$"
)
PRICE_SUFFIX = re.compile(r"\s*(?:rupees\b|రూపాయలు|रुपये)")


def fee_amounts(text: str, *, include_unmarked: bool = False) -> set[str]:
    """Compare explicit prices and catch bare figures in generated fee answers."""
    text = normalize_text(text)
    amounts = set()
    for match in PRICE_NUMBER.finditer(text):
        whole, _, fraction = match.group().replace(",", "").partition(".")
        if (
            PRICE_PREFIX.search(text, max(0, match.start() - 24), match.start())
            or PRICE_SUFFIX.match(text, match.end())
            or (include_unmarked and len(whole) >= 3)
        ):
            amounts.add(whole + "." + fraction.rstrip("0"))
    return amounts


PARTIAL_PRICE = re.compile(
    r"\b(?:deposit|discount|installments?|instalments?|advance|registration|monthly|emi)\b"
    r"|డిపాజిట్|వాయిదా|తగ్గింపు|అడ్వాన్స్|డిస్కౌంట్|किस्त|छूट|जमा|एडवांस"
)
PRICE_SCALE = re.compile(
    r"\b(?:hundreds?|thousands?|lakhs?|crores?|million)\b|వంద|వేలు|వేల|లక్ష|కోటి"
    r"|सौ|हजार|हज़ार|लाख|करोड़|\d\s*[km]\b"
)
FEE_LABEL = re.compile(r"\bfees?\b|ఫీజు|ఫీస్|फीस")


def supported_fee_totals(content: str) -> set[str]:
    """Exclude mixed or partial price statements from total fee evidence."""
    totals = set()
    for clause in re.split(r"[;।\n]|(?<!\brs)\.(?=\s|$)|,(?!\d)", content.casefold()):
        clause = normalize_text(clause)
        if not FEE_LABEL.search(clause) or PARTIAL_PRICE.search(clause) or PRICE_SCALE.search(clause):
            continue
        amounts = fee_amounts(clause)
        if len(amounts) == 1:
            totals.update(amounts)
    return totals


def unsupported_fee_reply(text: str, knowledge: Sequence[KnowledgeRetrievalResult]) -> bool:
    # Do not guess values for scaled or written-out prices.
    if PRICE_SCALE.search(text):
        return True
    figures = fee_amounts(text, include_unmarked=True)
    if not figures:
        return bool(re.search(r"\brupees?\b|రూపాయ|रुपय", text))
    if PARTIAL_PRICE.search(text):
        return True
    totals = {
        amount for entry in knowledge
        for amount in supported_fee_totals(entry.content)
    }
    return len(totals) != 1 or figures != totals


def evaluate_generated_response(
    response: LLMResponse,
    *,
    user_message: str,
    intent_detection: Optional[
        IntentDetectionResponse
    ] = None,
    context_resolution: Optional[ConversationContextResolution] = None,
    knowledge_results: Sequence[KnowledgeRetrievalResult] = (),
    preferred_language: str = "en",
) -> SafetyDecision:

    if not isinstance(response, LLMResponse):
        raise ValueError(
            "A validated LLM response is required"
        )

    language = resolve_safety_language(
        user_message,
        intent_detection=intent_detection,
        preferred_language=preferred_language,
    )

    # Do not return truncated or unusually long
    # customer-facing responses.

    if response.finish_reason == "length":

        return block_generation(
            "response_validation",
            language,
        )

    if len(response.content.split()) > MAX_RESPONSE_WORDS:

        return block_generation(
            "response_validation",
            language,
        )

    text = normalize_text(response.content).replace("\u200c", "").replace("\u200d", "")
    if UNVERIFIED_CLAIM.search(text):
        return block_generation("response_validation", language)

    if (context_resolution and context_resolution.resolved_subject
            and context_resolution.requested_attribute == "fee"):
        # Only the subject-filtered evidence supplied to this request counts.
        if unsupported_fee_reply(text, knowledge_results):
            return block_generation("response_validation", language)

    return allow_generation(
        "response_checks_passed"
    )


# --------------------------------------------------
# DETERMINISTIC FALLBACK RESPONSE
# --------------------------------------------------



def build_safety_response(
    decision: SafetyDecision,
    *,
    attempted_response: Optional[LLMResponse] = None,
) -> LLMResponse:
    """Build a deterministic response with optional LLM metadata."""

    if not isinstance(decision, SafetyDecision):
        raise ValueError(
            "A safety decision is required"
        )

    if decision.allow_generation:
        raise ValueError(
            "Allowed decisions cannot produce a fallback"
        )

    if not decision.fallback_content:
        raise ValueError(
            "Safety fallback content is required"
        )

    attempted_generation = None

    if attempted_response is not None:

        if not isinstance(
            attempted_response,
            LLMResponse,
        ):
            raise ValueError(
                "Invalid attempted LLM response"
            )

        if attempted_response.provider == SAFETY_PROVIDER:
            raise ValueError(
                "A safety fallback is not an LLM attempt"
            )

        if attempted_response.attempted_generation is not None:
            raise ValueError(
                "Nested attempted generation is not supported"
            )

        attempted_generation = LLMAttemptedGeneration(
            provider=attempted_response.provider,
            model=attempted_response.model,
            finish_reason=attempted_response.finish_reason,
            usage=(
                attempted_response.usage.model_copy(deep=True)
                if attempted_response.usage is not None
                else None
            ),
        )

    return LLMResponse(
        content=decision.fallback_content,
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
        attempted_generation=attempted_generation,
    )
