"""Synthetic listening fixtures only. No customer, offer or action records."""
RATES = (100, 85, 90, 95, 105, 110, 115)
# Audience, topic, spoken reference, exact critical phrase.
CASES = [
    ("te", "welcome", "నమస్కారమండి. నేను మాయ, మీ ఏఐ సహాయకురాలిని.", "మాయ"),
    ("te", "fee", "కోర్సు ఫీజు ఎనిమిది వేల రూపాయలు. వాయిదాల వివరాలు కావాలా?", "ఎనిమిది వేల"),
    ("te", "timing", "రోజూ ఉదయం తొమ్మిదింటికా, సాయంత్రం ఆరింటికా? మీకు ఏది వీలుగా ఉంటుంది?", "సాయంత్రం ఆరింటికా"),
    ("te", "objection", "అర్థమైందండి. మీకు సమయం కావాలంటే తీరిగ్గా ఆలోచించండి.", "సమయం"),
    ("te", "handoff", "మీరు నేరుగా మాట్లాడాలనుకుంటున్నారు కదా. ఎవరిని సంప్రదించాలో చెప్పనా?", "నేరుగా"),
    ("mix", "correction", "పైథాన్ కాదు, డేటా అనలిటిక్స్ కదా?", "పైథాన్ కాదు"),
    ("mix", "emi", "ఈఎంఐ గురించి అడుగుతున్నారా? పూర్తి వివరాలు చూసి చెప్తాను.", "ఈఎంఐ"),
    ("mix", "demo", "వీకెండ్ డెమో క్లాస్ కావాలా? మీకు శనివారం వీలవుతుందా?", "శనివారం"),
    ("mix", "course", "ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ కోర్సు మీద ఆసక్తి ఉందా?", "ఆర్టిఫిషియల్ ఇంటెలిజెన్స్"),
    ("mix", "callback", "కాల్ కోసం ఎదురుచూశారు కదా, సారీ అండి. మళ్ళీ ఎప్పుడు మాట్లాడితే మీకు వీలవుతుంది?", "ఎప్పుడు"),
    ("hi", "welcome", "नमस्ते, मैं माया हूँ, आपकी एआई असिस्टेंट।", "माया"),
    ("hi", "fee", "कोर्स की फीस आठ हजार रुपये है। क्या आप किस्तों के बारे में जानना चाहेंगे?", "आठ हजार"),
    ("hi", "clarify", "माफ कीजिए, आप किस कोर्स की बात कर रहे हैं?", "किस कोर्स"),
    ("hi", "admission", "दाखिले के लिए आपको किन कागजों की जरूरत होगी, मैं बताऊँ?", "दाखिले"),
    ("hi", "rejection", "ठीक है, आप अभी बात नहीं करना चाहते।", "नहीं"),
    ("en", "welcome", "Hello, I am Maya, your AI assistant.", "Maya"),
    ("en", "fee", "The course fee is eight thousand rupees. Would you like to discuss installments?", "eight thousand"),
    ("en", "anger", "I am sorry you had to call again. What went wrong?", "sorry"),
    ("en", "interest", "Would you like a demo before you decide?", "demo"),
    ("en", "followup", "Would Tuesday morning work for a follow up, or would you prefer another day?", "Tuesday"),
]
# Single-speed probes use the same text for every Telugu candidate.
PROBES = [
    ("te", "name", "శ్రీనివాస్ గారూ, మీకు ఏ సమయం వీలవుతుంది?", "శ్రీనివాస్"),
    ("te", "date", "మీరు చెప్పింది జనవరి పదిహేను కదా?", "జనవరి పదిహేను"),
    ("te", "phone", "నంబరు చివరి నాలుగు అంకెలు సున్నా ఏడు మూడు రెండు కదా?", "సున్నా ఏడు మూడు రెండు"),
    ("te", "address", "విజయవాడలో బెంజ్ సర్కిల్ దగ్గరా?", "విజయవాడలో"),
    ("te", "decline", "సరే అండి. ఇప్పుడు మీకు ఆసక్తి లేదని అర్థమైంది.", "ఆసక్తి లేదని"),
    ("mix", "discount", "డిస్కౌంట్ ఉందో లేదో ఇంకా తెలియదండి.", "ఇంకా తెలియదండి"),
    ("mix", "booking", "డెమో బుక్ చేయడానికి ముందు తేదీని ఒకసారి చూసుకుందామా?", "ముందు"),
    ("te", "confusion", "ఏ భాగం మళ్ళీ చెప్పమంటారు?", "మళ్ళీ"),
    ("mix", "appointment", "అపాయింట్మెంట్ ఖరారైందో లేదో ఆఫీసులో అడగాలి.", "ఆఫీసులో"),
    ("te", "ack", "అవునండి, వింటున్నాను.", "అవునండి"),
]


def trials(language):
    # Rotate presentation order to avoid pairing every slow rate with warm-up.
    for i, (lang, topic, text, entity) in enumerate(CASES + PROBES):
        if lang == language:
            offset = i % len(RATES)
            rates = RATES[offset:] + RATES[:offset] if i < len(CASES) else (100,)
            for speed in rates:
                yield f"{lang}-{topic}-{speed}", text, entity, speed / 100
