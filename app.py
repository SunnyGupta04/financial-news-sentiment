import json
import os

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analysis import align_to_trading_days, fetch_news_long, fetch_prices_long, score

CACHE_DIR = "llm_cache"
TICKERS = [t.strip().upper() for t in os.getenv("TICKERS", "AAPL,MSFT,NVDA,TSLA,AMZN").split(",")]
COMPANY_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "TSLA": "Tesla", "AMZN": "Amazon"}

LANGUAGES = {
    "English": {"code": "en", "voices": ["en-IN", "en-GB", "en-US", "en"]},
    "हिन्दी · Hindi": {"code": "hi", "voices": ["hi-IN", "hi"]},
    "ગુજરાતી · Gujarati": {"code": "gu", "voices": ["gu-IN", "gu"]},
    "ਪੰਜਾਬੀ · Punjabi": {"code": "pa", "voices": ["pa-IN", "pa"]},
    "தமிழ் · Tamil": {"code": "ta", "voices": ["ta-IN", "ta"]},
    "తెలుగు · Telugu": {"code": "te", "voices": ["te-IN", "te"]},
    "ಕನ್ನಡ · Kannada": {"code": "kn", "voices": ["kn-IN", "kn"]},
}

STRINGS = {
    "en": {
        "app_title": "Financial News Sentiment Analyzer",
        "hero": "Does the mood of a company's news match how its share price moves? This app checks that for five big technology companies, using two different ways of reading the news.",
        "sb_company": "Choose a company",
        "sb_language": "Language / भाषा / ભાષા / ਭਾਸ਼ਾ / மொழி / భాష / ಭಾಷೆ",
        "sb_how_title": "How to use this app",
        "sb_how": "1. Pick a company.\n2. Pick your language.\n3. Press Play to hear the guide.\n4. Read the numbers, charts, and verdict below.",
        "voice_title": "🔊 Listen to the guide",
        "voice_caption": "The guide reads the page out loud. You can pause, resume, stop, or jump to any part.",
        "btn_play": "▶ Play from start", "btn_pause": "⏸ Pause", "btn_resume": "⏯ Resume", "btn_stop": "⏹ Stop",
        "jump": "Or jump to a part:", "press_play": "Press Play to hear the guide.",
        "st_speaking": "Speaking: {t} ({i} / {n})", "st_done": "Finished. Press Play to hear it again.",
        "st_paused": "Paused. Press Resume to continue.", "st_resumed": "Continuing...",
        "st_stopped": "Stopped. Press Play to start again.",
        "no_voice": "Your device has no voice for this language, so the guide is shown as text. Try Chrome or Edge, or pick English.",
        "part": "Part",
        "s_big": "1. The big picture", "s_match": "2. Does the news mood match the share price?",
        "s_vs": "3. VADER and AI: two ways of reading the news", "s_charts": "4. The charts",
        "s_headlines": "5. Latest headlines, explained", "s_verdict": "6. Final verdict",
        "lbl_company": "Company", "lbl_days": "Trading days analysed", "lbl_price": "Latest closing price",
        "note_days": "days with both news and a share price", "note_price": "the most recent price in the data",
        "match_title": "How to read these numbers",
        "match_body": "Each number is a <b>correlation</b>, from <b>-1 to +1</b>. <b>Close to +1</b>: good news and rising prices tend to happen together. <b>Close to -1</b>: they tend to move in opposite directions. <b>Close to 0</b>: no clear pattern. The data covers only a few dozen days, so treat every number as a hint, not proof.",
        "same_day": "same day", "next_day": "next day",
        "q_same": "Does the mood match the price move on the same day?",
        "q_next": "Does today's mood predict tomorrow's price move?",
        "p_none": "No clear pattern.", "p_weak": "Weak pattern:", "p_mod": "Moderate pattern:", "p_strong": "Strong pattern:",
        "p_up": "good news tends to go with rising prices.", "p_down": "negative news tends to go with falling prices.",
        "simple_title": "The simple idea",
        "simple_body": "Imagine two people reading the same news. <b>The first</b> has a list of happy and sad words and counts them. <b>The second</b> is an analyst who reads the whole story and asks: is this good or bad for the share price? VADER is the first person. The AI is the second.",
        "vader_title": "🟣 VADER: the word counter",
        "vader_body": "A free, fast tool with a dictionary of words. Words like <i>gain, record, beat</i> add points to positive. Words like <i>loss, lawsuit, fall</i> add points to negative. It does not understand the story. It covers all 90 days.",
        "ai_title": "🟠 AI: the story reader",
        "ai_body": "A large language model, a program trained on huge amounts of text. It reads each headline and asks how it may affect the share price. It understands context, so it can catch good-sounding news that hides bad news. It is slower, so it covers the latest 50 articles per company.",
        "ex_title": "A real example from this project",
        "ex_body": "The headline <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER says +0.88 (very positive)</b>, because it sees <i>rise</i> and <i>gains</i>.<br>🟠 <b>The AI says -0.20 (slightly negative)</b>, because a rise before results can signal uncertainty for Apple.<br>VADER reads the words. The AI reads the meaning.",
        "cannot_title": "What this app can and cannot tell you",
        "cannot_body": "This app reads <b>news wording</b> and <b>past share prices</b>. It cannot see profits, debts, plans, or the wider market. So it cannot tell you whether to buy or sell. It only shows whether news mood has matched price moves in the past, and how much the two methods agree.",
        "split_title": "6a. How positive or negative the news has been",
        "vader_bars": "🟣 VADER (word counter, all days)", "ai_bars": "🟠 AI (story reader, latest articles)",
        "pos": "😊 Positive days", "neu": "😐 Neutral days", "neg": "😟 Negative days",
        "agree_title": "6b. Do the two methods agree?",
        "agree_help": "The share of articles where both methods give the same label. The lower it is, the more they disagree.",
        "ev_title": "6c. How strong is the evidence that news mood predicts the next day?",
        "ev_caption": "Evidence strength: {v}%  (0% = none, 100% = a perfect, reliable pattern)",
        "ev_low": "Not enough evidence to use news mood for buy or sell decisions.",
        "ev_mid": "Weak to moderate evidence. News mood can be one small input, never the only one.",
        "ev_high": "Stronger evidence, but the sample is still small. Confirm with other research.",
        "ev_note": "This strength comes from next-day correlations, which are small and based on few days. Past patterns do not reliably repeat in share prices.",
        "verdict_label": "Verdict",
        "check_title": "Your decision checklist",
        "check_body": "Before any buy or sell decision: 1. Read the company's own reports. 2. Look at its profits, debts, and plans. 3. Think about how much you can afford to lose. 4. Speak to a qualified financial advisor.",
        "disclaimer": "This is not financial advice. The app does not tell you to buy, sell, or hold any share.",
        "sp_welcome": "Hello, and welcome. I am your guide. Let's look at one simple question together. Does the mood of the news about {name} match the way its share price moves? We have {days} trading days of data. The latest closing price is {price} dollars.",
        "sp_vader": "First, let's understand VADER. Think of it as a word counter. It has a list of words, and each word has a mood score. Gain and record are positive. Loss and lawsuit are negative. It is fast and free, but it does not understand what a story means.",
        "sp_ai": "Now the AI. This is a large language model, a program trained on huge amounts of text. It reads each headline like a human analyst would, and asks how it may affect the share price. It understands context, but it is slower, so it reads the latest {n} articles.",
        "sp_example": "Here is an example. The headline says: Asia stocks rise as tech gains ahead of Apple results. VADER scores it plus 0.88, very positive, because it sees rise and gains. The AI scores it minus 0.20, slightly negative, because a rise before results can mean uncertainty. VADER reads the words. The AI reads the meaning.",
        "sp_same": "Now the same day numbers for {name}. VADER's correlation is {vn}. {vt} The AI's correlation is {an}. {at}",
        "sp_next": "Next, the next day numbers. VADER's correlation is {vn}. {vt} The AI's correlation is {an}. {at}",
        "sp_charts": "The top chart shows the news mood. The purple line is VADER. The orange dots are the AI. Red means negative. The bottom chart shows the share price in green, with red dots on days the stock fell.",
        "sp_headlines": "Below the charts is a table of recent headlines, with the AI's mood for each story and its reason.",
        "sp_verdict": "Now the final verdict for {name}. VADER found {vs}. The AI found {as_}. {ag} The evidence that news mood predicts the next day is {ev} percent. {evt} This app cannot see profits, debts, or plans. Before any decision, speak to a qualified financial advisor.",
        "sp_note": "Remember, this is a student project. It shows patterns in a small sample. It does not prove that news moves prices, and it is not financial advice.",
        "w_agree": "The two methods agree on about {a} percent of articles.",
        "w_no_agree": "There is not enough AI data to compare the two methods.",
        "w_split": "{p} percent positive, {n} percent neutral, and {g} percent negative.",
        "w_no_data": "no data yet", "w_plus": "plus", "w_minus": "minus",
    },
    "hi": {
        "app_title": "वित्तीय समाचार भावना विश्लेषक",
        "hero": "क्या किसी कंपनी की खबरों का माहौल उसके शेयर भाव की चाल से मेल खाता है? यह ऐप पाँच बड़ी टेक कंपनियों के लिए दो अलग तरीकों से यह जाँचता है।",
        "sb_company": "कंपनी चुनें", "sb_how_title": "इस ऐप का उपयोग कैसे करें",
        "sb_how": "1. कंपनी चुनें।\n2. अपनी भाषा चुनें।\n3. गाइड सुनने के लिए ▶ दबाएँ।\n4. नीचे के आँकड़े, चार्ट और निर्णय पढ़ें।",
        "voice_title": "🔊 गाइड सुनें",
        "voice_caption": "गाइड पूरा पेज ज़ोर से पढ़कर सुनाती है। आप रोक सकते हैं, फिर चला सकते हैं, बंद कर सकते हैं, या किसी भी हिस्से पर जा सकते हैं।",
        "btn_play": "▶ शुरू से चलाएँ", "btn_pause": "⏸ रोकें", "btn_resume": "⏯ फिर चलाएँ", "btn_stop": "⏹ बंद करें",
        "jump": "या किसी हिस्से पर जाएँ:", "press_play": "गाइड सुनने के लिए ▶ दबाएँ।",
        "st_speaking": "बोल रही है: {t} ({i} / {n})", "st_done": "समाप्त। फिर सुनने के लिए ▶ दबाएँ।",
        "st_paused": "रुका हुआ है। जारी रखने के लिए फिर चलाएँ दबाएँ।", "st_resumed": "जारी है...",
        "st_stopped": "बंद हो गया। फिर से शुरू करने के लिए ▶ दबाएँ।",
        "no_voice": "आपके डिवाइस में इस भाषा की आवाज़ नहीं है, इसलिए गाइड लिखित रूप में दिख रही है। Chrome या Edge आज़माएँ, या अंग्रेज़ी चुनें।",
        "part": "भाग",
        "s_big": "1. पूरी तस्वीर", "s_match": "2. क्या खबरों का माहौल शेयर भाव से मेल खाता है?",
        "s_vs": "3. VADER और AI: खबरें पढ़ने के दो तरीके", "s_charts": "4. चार्ट",
        "s_headlines": "5. ताज़ा खबरें, समझाई गई", "s_verdict": "6. अंतिम निर्णय",
        "lbl_company": "कंपनी", "lbl_days": "विश्लेषित ट्रेडिंग दिन", "lbl_price": "ताज़ा बंद भाव",
        "note_days": "वे दिन जिनमें खबर और शेयर भाव दोनों हैं", "note_price": "डेटा में सबसे नया भाव",
        "match_title": "इन आँकड़ों को कैसे पढ़ें",
        "match_body": "हर आँकड़ा एक <b>सहसंबंध</b> है, जो <b>-1 से +1</b> तक होता है। <b>+1 के पास</b>: अच्छी खबर और बढ़ते भाव साथ-साथ होते हैं। <b>-1 के पास</b>: वे उल्टी दिशा में चलते हैं। <b>0 के पास</b>: कोई साफ़ पैटर्न नहीं। डेटा केवल कुछ दर्जन दिनों का है, इसलिए हर आँकड़े को संकेत समझें, प्रमाण नहीं।",
        "same_day": "उसी दिन", "next_day": "अगले दिन",
        "q_same": "क्या माहौल उसी दिन के भाव बदलाव से मेल खाता है?",
        "q_next": "क्या आज का माहौल कल के भाव बदलाव का संकेत देता है?",
        "p_none": "कोई साफ़ पैटर्न नहीं।", "p_weak": "कमज़ोर पैटर्न:", "p_mod": "मध्यम पैटर्न:", "p_strong": "मज़बूत पैटर्न:",
        "p_up": "अच्छी खबरें अक्सर बढ़ते भाव के साथ होती हैं।", "p_down": "नकारात्मक खबरें अक्सर गिरते भाव के साथ होती हैं।",
        "simple_title": "सीधा सा विचार",
        "simple_body": "सोचिए दो लोग एक ही खबर पढ़ रहे हैं। <b>पहला व्यक्ति</b> अच्छे और बुरे शब्दों की सूची लेकर गिनता है। <b>दूसरा व्यक्ति</b> एक विश्लेषक है जो पूरी खबर पढ़कर पूछता है: क्या यह शेयर भाव के लिए अच्छा है या बुरा? VADER पहला व्यक्ति है। AI दूसरा।",
        "vader_title": "🟣 VADER: शब्द गिनने वाला",
        "vader_body": "एक मुफ़्त और तेज़ उपकरण, जिसमें शब्दों की सूची है। <i>बढ़त, रिकॉर्ड, जीत</i> जैसे शब्द सकारात्मक अंक देते हैं। <i>घाटा, मुकदमा, गिरावट</i> जैसे शब्द नकारात्मक अंक देते हैं। यह कहानी का मतलब नहीं समझता। यह सभी 90 दिनों को कवर करता है।",
        "ai_title": "🟠 AI: कहानी पढ़ने वाला",
        "ai_body": "एक बड़ा भाषा मॉडल, जिसे भारी मात्रा में टेक्स्ट पर सिखाया गया है। यह हर हेडलाइन पढ़कर सोचता है कि इसका शेयर भाव पर क्या असर हो सकता है। यह संदर्भ समझता है, इसलिए अच्छे दिखने वाली पर छिपी बुरी खबर पकड़ सकता है। यह धीमा है, इसलिए हर कंपनी की ताज़ा 50 खबरें पढ़ता है।",
        "ex_title": "इस प्रोजेक्ट का एक असली उदाहरण",
        "ex_body": "हेडलाइन <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER कहता है +0.88 (बहुत सकारात्मक)</b>, क्योंकि उसे <i>rise</i> और <i>gains</i> दिखते हैं।<br>🟠 <b>AI कहता है -0.20 (हल्का नकारात्मक)</b>, क्योंकि नतीजों से पहले उछाल Apple के लिए अनिश्चितता का संकेत हो सकता है।<br>VADER शब्द पढ़ता है। AI अर्थ पढ़ता है।",
        "cannot_title": "यह ऐप क्या बता सकता है और क्या नहीं",
        "cannot_body": "यह ऐप <b>खबरों के शब्द</b> और <b>पुराने शेयर भाव</b> पढ़ता है। यह मुनाफ़ा, कर्ज़, योजनाएँ या बड़ा बाज़ार नहीं देख सकता। इसलिए यह नहीं बता सकता कि खरीदें या बेचें। यह केवल दिखाता है कि अतीत में खबरों का माहौल भाव की चाल से कितना मेल खाता रहा, और दोनों तरीके कितना सहमत हैं।",
        "split_title": "6a. खबरें कितनी सकारात्मक या नकारात्मक रही हैं",
        "vader_bars": "🟣 VADER (शब्द गिनती, सभी दिन)", "ai_bars": "🟠 AI (कहानी पढ़ने वाला, ताज़ा खबरें)",
        "pos": "😊 सकारात्मक दिन", "neu": "😐 तटस्थ दिन", "neg": "😟 नकारात्मक दिन",
        "agree_title": "6b. क्या दोनों तरीके सहमत हैं?",
        "agree_help": "वह हिस्सा जिसमें दोनों तरीके एक ही लेबल देते हैं। यह जितना कम, उतना ही वे असहमत हैं।",
        "ev_title": "6c. क्या प्रमाण है कि खबरों का माहौल अगले दिन का संकेत देता है?",
        "ev_caption": "प्रमाण की ताकत: {v}% (0% = कोई नहीं, 100% = पूर्ण और भरोसेमंद पैटर्न)",
        "ev_low": "खरीद या बिक्री के फैसले के लिए खबरों के माहौल पर भरोसा करने का पर्याप्त प्रमाण नहीं है।",
        "ev_mid": "कमज़ोर से मध्यम प्रमाण। खबरों का माहौल एक छोटा इनपुट हो सकता है, अकेला आधार नहीं।",
        "ev_high": "प्रमाण मज़बूत है, पर नमूना अब भी छोटा है। दूसरे शोध से पुष्टि करें।",
        "ev_note": "यह ताकत अगले दिन के सहसंबंधों से आती है, जो छोटे और कुछ ही दिनों पर आधारित हैं। अतीत के पैटर्न शेयर भावों में भरोसेमंद रूप से नहीं दोहराते।",
        "verdict_label": "निर्णय",
        "check_title": "आपकी निर्णय सूची",
        "check_body": "खरीद या बिक्री से पहले: 1. कंपनी की अपनी रिपोर्ट पढ़ें। 2. उसका मुनाफ़ा, कर्ज़ और योजनाएँ देखें। 3. सोचें कि आप कितना नुकसान झेल सकते हैं। 4. किसी योग्य वित्तीय सलाहकार से बात करें।",
        "disclaimer": "यह वित्तीय सलाह नहीं है। यह ऐप आपको कोई शेयर खरीदने, बेचने या रखने के लिए नहीं कहता।",
        "sp_welcome": "नमस्ते, स्वागत है। मैं आपकी गाइड हूँ। आइए मिलकर एक सीधा सवाल देखें। क्या {name} के बारे में खबरों का माहौल उसके शेयर भाव की चाल से मेल खाता है? हमारे पास {days} ट्रेडिंग दिनों का डेटा है। ताज़ा बंद भाव {price} डॉलर है।",
        "sp_vader": "पहले VADER को समझें। इसे शब्द गिनने वाला समझिए। इसके पास शब्दों की सूची है, और हर शब्द का एक मूड स्कोर है। बढ़त और रिकॉर्ड सकारात्मक हैं। घाटा और मुकदमा नकारात्मक हैं। यह तेज़ और मुफ़्त है, पर कहानी का मतलब नहीं समझता।",
        "sp_ai": "अब AI। यह एक बड़ा भाषा मॉडल है, जिसे भारी मात्रा में टेक्स्ट पर सिखाया गया है। यह हर हेडलाइन को एक इंसानी विश्लेषक की तरह पढ़ता है, और पूछता है कि इसका शेयर भाव पर क्या असर हो सकता है। यह संदर्भ समझता है, पर धीमा है, इसलिए यह ताज़ा {n} खबरें पढ़ता है।",
        "sp_example": "एक उदाहरण लीजिए। हेडलाइन कहती है: Asia stocks rise as tech gains ahead of Apple results। VADER इसे प्लस 0.88 देता है, बहुत सकारात्मक, क्योंकि उसे rise और gains दिखते हैं। AI इसे माइनस 0.20 देता है, हल्का नकारात्मक, क्योंकि नतीजों से पहले उछाल अनिश्चितता हो सकता है। VADER शब्द पढ़ता है। AI अर्थ पढ़ता है।",
        "sp_same": "अब {name} के लिए उसी दिन के आँकड़े। VADER का सहसंबंध {vn} है। {vt} AI का सहसंबंध {an} है। {at}",
        "sp_next": "अब अगले दिन के आँकड़े। VADER का सहसंबंध {vn} है। {vt} AI का सहसंबंध {an} है। {at}",
        "sp_charts": "ऊपर वाला चार्ट खबरों का माहौल दिखाता है। बैंगनी रेखा VADER है। नारंगी बिंदु AI हैं। लाल का मतलब नकारात्मक। नीचे वाला चार्ट हरी रेखा में शेयर भाव दिखाता है, और जिन दिनों भाव गिरा उन पर लाल बिंदु हैं।",
        "sp_headlines": "चार्ट के नीचे ताज़ा खबरों की तालिका है, जिसमें हर खबर के लिए AI का माहौल और उसका कारण है।",
        "sp_verdict": "अब {name} का अंतिम निर्णय। VADER के अनुसार {vs}। AI के अनुसार {as_}। {ag} अगले दिन का संकेत देने का प्रमाण {ev} प्रतिशत है। {evt} यह ऐप मुनाफ़ा, कर्ज़ या योजनाएँ नहीं देख सकता। किसी भी फैसले से पहले किसी योग्य वित्तीय सलाहकार से बात करें।",
        "sp_note": "याद रखें, यह एक छात्र प्रोजेक्ट है। यह छोटे नमूने में पैटर्न दिखाता है। यह साबित नहीं करता कि खबरें भाव हिलाती हैं, और यह वित्तीय सलाह नहीं है।",
        "w_agree": "दोनों तरीके लगभग {a} प्रतिशत खबरों पर सहमत हैं।",
        "w_no_agree": "दोनों तरीकों की तुलना के लिए पर्याप्त AI डेटा नहीं है।",
        "w_split": "{p} प्रतिशत सकारात्मक, {n} प्रतिशत तटस्थ, और {g} प्रतिशत नकारात्मक।",
        "w_no_data": "अभी डेटा नहीं", "w_plus": "प्लस", "w_minus": "माइनस",
    },
    "gu": {
        "app_title": "નાણાકીય સમાચાર ભાવના વિશ્લેષક",
        "hero": "કંપનીના સમાચારનો મૂડ તેના શેરના ભાવની ચાલ સાથે મેળ ખાય છે? આ એપ પાંચ મોટી ટેક કંપનીઓ માટે બે જુદી રીતે આ તપાસે છે.",
        "sb_company": "કંપની પસંદ કરો", "sb_how_title": "આ એપ કેવી રીતે વાપરવી",
        "sb_how": "1. કંપની પસંદ કરો.\n2. તમારી ભાષા પસંદ કરો.\n3. ગાઈડ સાંભળવા ▶ દબાવો.\n4. નીચેના આંકડા, ચાર્ટ અને નિર્ણય વાંચો.",
        "voice_title": "🔊 ગાઈડ સાંભળો",
        "voice_caption": "ગાઈડ આખું પેજ મોટેથી વાંચી સંભળાવે છે. તમે થોભાવી, ફરી ચાલુ, બંધ કરી શકો છો, અથવા કોઈ પણ ભાગ પર જઈ શકો છો.",
        "btn_play": "▶ શરૂઆતથી ચલાવો", "btn_pause": "⏸ થોભાવો", "btn_resume": "⏯ ફરી ચલાવો", "btn_stop": "⏹ બંધ કરો",
        "jump": "અથવા કોઈ ભાગ પર જાઓ:", "press_play": "ગાઈડ સાંભળવા ▶ દબાવો.",
        "st_speaking": "બોલી રહ્યા છીએ: {t} ({i} / {n})", "st_done": "પૂરું. ફરી સાંભળવા ▶ દબાવો.",
        "st_paused": "થોભાવ્યું. ચાલુ રાખવા ફરી ચલાવો દબાવો.", "st_resumed": "ચાલુ છે...",
        "st_stopped": "બંધ કર્યું. ફરી શરૂ કરવા ▶ દબાવો.",
        "no_voice": "તમારા ઉપકરણમાં આ ભાષાનો અવાજ નથી, એટલે ગાઈડ લખાણ તરીકે દેખાય છે. Chrome અથવા Edge અજમાવો, અથવા અંગ્રેજી પસંદ કરો.",
        "part": "ભાગ",
        "s_big": "1. મોટું ચિત્ર", "s_match": "2. શું સમાચારનો મૂડ શેરના ભાવ સાથે મેળ ખાય છે?",
        "s_vs": "3. VADER અને AI: સમાચાર વાંચવાની બે રીતો", "s_charts": "4. ચાર્ટ",
        "s_headlines": "5. તાજા હેડલાઇન્સ, સમજૂતી સાથે", "s_verdict": "6. અંતિમ નિર્ણય",
        "lbl_company": "કંપની", "lbl_days": "વિશ્લેષિત ટ્રેડિંગ દિવસો", "lbl_price": "તાજો બંધ ભાવ",
        "note_days": "જે દિવસોમાં સમાચાર અને શેર ભાવ બંને છે", "note_price": "ડેટામાં સૌથી તાજો ભાવ",
        "match_title": "આ આંકડા કેવી રીતે વાંચવા",
        "match_body": "દરેક આંકડો એક <b>સહસંબંધ</b> છે, જે <b>-1 થી +1</b> સુધીનો હોય છે. <b>+1 ની નજીક</b>: સારા સમાચાર અને વધતા ભાવ સાથે થાય છે. <b>-1 ની નજીક</b>: તેઓ વિરુદ્ધ દિશામાં ચાલે છે. <b>0 ની નજીક</b>: કોઈ સ્પષ્ટ પેટર્ન નથી. ડેટા માત્ર થોડા ડઝન દિવસોનો છે, એટલે દરેક આંકડાને સંકેત ગણો, સાબિતી નહીં.",
        "same_day": "એ જ દિવસે", "next_day": "બીજા દિવસે",
        "q_same": "શું મૂડ એ જ દિવસના ભાવ ફેરફાર સાથે મેળ ખાય છે?",
        "q_next": "શું આજનો મૂડ કાલના ભાવ ફેરફારની આગાહી કરે છે?",
        "p_none": "કોઈ સ્પષ્ટ પેટર્ન નથી.", "p_weak": "નબળી પેટર્ન:", "p_mod": "મધ્યમ પેટર્ન:", "p_strong": "મજબૂત પેટર્ન:",
        "p_up": "સારા સમાચાર સામાન્ય રીતે વધતા ભાવ સાથે જાય છે.", "p_down": "નકારાત્મક સમાચાર સામાન્ય રીતે ઘટતા ભાવ સાથે જાય છે.",
        "simple_title": "સરળ વિચાર",
        "simple_body": "કલ્પના કરો કે બે લોકો એક જ સમાચાર વાંચી રહ્યા છે. <b>પહેલો માણસ</b> સારા અને ખરાબ શબ્દોની યાદી લઈને ગણતરી કરે છે. <b>બીજો માણસ</b> એક વિશ્લેષક છે જે આખી વાર્તા વાંચીને પૂછે છે: શું આ શેરના ભાવ માટે સારું છે કે ખરાબ? VADER પહેલો માણસ છે. AI બીજો છે.",
        "vader_title": "🟣 VADER: શબ્દ ગણનાર",
        "vader_body": "એક મફત અને ઝડપી સાધન, જેમાં શબ્દોની યાદી છે. <i>વધારો, રેકોર્ડ, જીત</i> જેવા શબ્દો સકારાત્મક ગુણ આપે છે. <i>નુકસાન, કેસ, ઘટાડો</i> જેવા શબ્દો નકારાત્મક ગુણ આપે છે. તે વાર્તાનો અર્થ સમજતું નથી. તે 90 દિવસ આવરી લે છે.",
        "ai_title": "🟠 AI: વાર્તા વાંચનાર",
        "ai_body": "એક મોટું ભાષા મોડેલ, જેને ખૂબ મોટા લખાણ પર તાલીમ આપવામાં આવી છે. તે દરેક હેડલાઇન વાંચીને વિચારે છે કે તેની શેરના ભાવ પર શું અસર થઈ શકે. તે સંદર્ભ સમજે છે, એટલે સારી લાગતી પણ છુપાયેલી ખરાબ ખબર પકડી શકે છે. તે ધીમું છે, એટલે દરેક કંપનીના તાજા 50 લેખ આવરી લે છે.",
        "ex_title": "આ પ્રોજેક્ટનું વાસ્તવિક ઉદાહરણ",
        "ex_body": "હેડલાઇન <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER કહે છે +0.88 (ખૂબ સકારાત્મક)</b>, કારણ કે તે <i>rise</i> અને <i>gains</i> જુએ છે.<br>🟠 <b>AI કહે છે -0.20 (થોડું નકારાત્મક)</b>, કારણ કે પરિણામ પહેલાંનો ઉછાળો Apple માટે અનિશ્ચિતતા સૂચવી શકે.<br>VADER શબ્દો વાંચે છે. AI અર્થ વાંચે છે.",
        "cannot_title": "આ એપ શું કહી શકે અને શું નહીં",
        "cannot_body": "આ એપ <b>સમાચારના શબ્દો</b> અને <b>ભૂતકાળના શેર ભાવ</b> વાંચે છે. તે નફો, દેવું, યોજનાઓ કે વ્યાપક બજાર જોઈ શકતી નથી. એટલે તે ખરીદવું કે વેચવું એ કહી શકતી નથી. તે ફક્ત બતાવે છે કે ભૂતકાળમાં સમાચારનો મૂડ ભાવની ચાલ સાથે કેટલો મેળ ખાતો હતો, અને બંને રીતો કેટલી સંમત છે.",
        "split_title": "6a. સમાચાર કેટલા સકારાત્મક કે નકારાત્મક રહ્યા છે",
        "vader_bars": "🟣 VADER (શબ્દ ગણતરી, બધા દિવસો)", "ai_bars": "🟠 AI (વાર્તા વાંચનાર, તાજા લેખ)",
        "pos": "😊 સકારાત્મક દિવસો", "neu": "😐 તટસ્થ દિવસો", "neg": "😟 નકારાત્મક દિવસો",
        "agree_title": "6b. શું બંને રીતો સંમત છે?",
        "agree_help": "જે લેખો પર બંને રીતો એક જ લેબલ આપે છે તેનો હિસ્સો. જેટલો ઓછો, તેટલી તેઓ વધુ અસંમત.",
        "ev_title": "6c. સમાચારનો મૂડ આવતા દિવસની આગાહી કરે છે તેનો પુરાવો કેટલો મજબૂત છે?",
        "ev_caption": "પુરાવાની મજબૂતી: {v}% (0% = કોઈ નહીં, 100% = સંપૂર્ણ અને ભરોસાપાત્ર પેટર્ન)",
        "ev_low": "ખરીદી કે વેચાણના નિર્ણય માટે સમાચારના મૂડ પર ભરોસો કરવા પૂરતો પુરાવો નથી.",
        "ev_mid": "નબળો થી મધ્યમ પુરાવો. સમાચારનો મૂડ એક નાનો ઇનપુટ હોઈ શકે, એકમાત્ર આધાર નહીં.",
        "ev_high": "પુરાવો મજબૂત છે, પણ નમૂનો હજી નાનો છે. બીજા સંશોધનથી પુષ્ટિ કરો.",
        "ev_note": "આ મજબૂતી આવતા દિવસના સહસંબંધ પરથી આવે છે, જે નાના અને થોડા દિવસો પર આધારિત છે. ભૂતકાળના પેટર્ન શેર ભાવમાં વિશ્વસનીય રીતે ફરી આવતા નથી.",
        "verdict_label": "નિર્ણય",
        "check_title": "તમારી નિર્ણય યાદી",
        "check_body": "ખરીદી કે વેચાણ પહેલાં: 1. કંપનીના પોતાના અહેવાલ વાંચો. 2. તેનો નફો, દેવું અને યોજનાઓ જુઓ. 3. વિચારો કે તમે કેટલું નુકસાન સહન કરી શકો. 4. લાયક નાણાકીય સલાહકાર સાથે વાત કરો.",
        "disclaimer": "આ નાણાકીય સલાહ નથી. આ એપ તમને કોઈ શેર ખરીદવા, વેચવા કે રાખવા કહેતી નથી.",
        "sp_welcome": "નમસ્તે, સ્વાગત છે. હું તમારી ગાઈડ છું. ચાલો સાથે મળીને એક સરળ સવાલ જોઈએ. {name} વિશેના સમાચારનો મૂડ તેના શેર ભાવની ચાલ સાથે મેળ ખાય છે? અમારી પાસે {days} ટ્રેડિંગ દિવસોનો ડેટા છે. તાજો બંધ ભાવ {price} ડૉલર છે.",
        "sp_vader": "પહેલા VADER સમજીએ. તેને શબ્દ ગણનાર માનો. તેની પાસે શબ્દોની યાદી છે, અને દરેક શબ્દનો મૂડ સ્કોર છે. વધારો અને રેકોર્ડ સકારાત્મક છે. નુકસાન અને કેસ નકારાત્મક છે. તે ઝડપી અને મફત છે, પણ વાર્તાનો અર્થ સમજતું નથી.",
        "sp_ai": "હવે AI. આ એક મોટું ભાષા મોડેલ છે, જેને ખૂબ લખાણ પર તાલીમ આપવામાં આવી છે. તે દરેક હેડલાઇન માનવ વિશ્લેષકની જેમ વાંચે છે, અને પૂછે છે કે શેર ભાવ પર તેની શું અસર થઈ શકે. તે સંદર્ભ સમજે છે, પણ ધીમું છે, એટલે તે તાજા {n} લેખ વાંચે છે.",
        "sp_example": "એક ઉદાહરણ લઈએ. હેડલાઇન કહે છે: Asia stocks rise as tech gains ahead of Apple results. VADER તેને પ્લસ 0.88 આપે છે, ખૂબ સકારાત્મક, કારણ કે તેને rise અને gains દેખાય છે. AI તેને માઇનસ 0.20 આપે છે, થોડું નકારાત્મક, કારણ કે પરિણામ પહેલાંનો ઉછાળો અનિશ્ચિતતા હોઈ શકે. VADER શબ્દો વાંચે છે. AI અર્થ વાંચે છે.",
        "sp_same": "હવે {name} માટે એ જ દિવસના આંકડા. VADER નો સહસંબંધ {vn} છે. {vt} AI નો સહસંબંધ {an} છે. {at}",
        "sp_next": "હવે બીજા દિવસના આંકડા. VADER નો સહસંબંધ {vn} છે. {vt} AI નો સહસંબંધ {an} છે. {at}",
        "sp_charts": "ઉપરનો ચાર્ટ સમાચારનો મૂડ બતાવે છે. જાંબલી રેખા VADER છે. નારંગી બિંદુ AI છે. લાલ એટલે નકારાત્મક. નીચેનો ચાર્ટ લીલી રેખામાં શેર ભાવ બતાવે છે, અને જે દિવસે ભાવ ઘટ્યો તે દિવસો પર લાલ બિંદુ છે.",
        "sp_headlines": "ચાર્ટ નીચે તાજા હેડલાઇન્સનું કોષ્ટક છે, જેમાં દરેક સમાચાર માટે AI નો મૂડ અને તેનું કારણ છે.",
        "sp_verdict": "હવે {name} નો અંતિમ નિર્ણય. VADER મુજબ {vs}. AI મુજબ {as_}. {ag} આવતા દિવસનો સંકેત આપે છે તેનો પુરાવો {ev} ટકા છે. {evt} આ એપ નફો, દેવું કે યોજનાઓ જોઈ શકતી નથી. કોઈ પણ નિર્ણય પહેલાં લાયક નાણાકીય સલાહકાર સાથે વાત કરો.",
        "sp_note": "યાદ રાખો, આ એક વિદ્યાર્થી પ્રોજેક્ટ છે. તે નાના નમૂનામાં પેટર્ન બતાવે છે. તે સાબિત કરતું નથી કે સમાચાર ભાવ હલાવે છે, અને તે નાણાકીય સલાહ નથી.",
        "w_agree": "બંને રીતો લગભગ {a} ટકા લેખો પર સંમત છે.",
        "w_no_agree": "બંને રીતોની તુલના માટે પૂરતો AI ડેટા નથી.",
        "w_split": "{p} ટકા સકારાત્મક, {n} ટકા તટસ્થ, અને {g} ટકા નકારાત્મક.",
        "w_no_data": "હજી ડેટા નથી", "w_plus": "પ્લસ", "w_minus": "માઇનસ",
    },
    "pa": {
        "app_title": "ਵਿੱਤੀ ਖ਼ਬਰਾਂ ਭਾਵਨਾ ਵਿਸ਼ਲੇਸ਼ਕ",
        "hero": "ਕੀ ਕੰਪਨੀ ਦੀਆਂ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਉਸਦੇ ਸ਼ੇਅਰ ਭਾਅ ਦੀ ਚਾਲ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ? ਇਹ ਐਪ ਪੰਜ ਵੱਡੀਆਂ ਟੈਕ ਕੰਪਨੀਆਂ ਲਈ ਦੋ ਵੱਖਰੇ ਤਰੀਕਿਆਂ ਨਾਲ ਇਹ ਜਾਂਚਦੀ ਹੈ।",
        "sb_company": "ਕੰਪਨੀ ਚੁਣੋ", "sb_how_title": "ਇਹ ਐਪ ਕਿਵੇਂ ਵਰਤਣੀ ਹੈ",
        "sb_how": "1. ਕੰਪਨੀ ਚੁਣੋ।\n2. ਆਪਣੀ ਭਾਸ਼ਾ ਚੁਣੋ।\n3. ਗਾਈਡ ਸੁਣਨ ਲਈ ▶ ਦਬਾਓ।\n4. ਹੇਠਾਂ ਦੇ ਅੰਕੜੇ, ਚਾਰਟ ਅਤੇ ਫ਼ੈਸਲਾ ਪੜ੍ਹੋ।",
        "voice_title": "🔊 ਗਾਈਡ ਸੁਣੋ",
        "voice_caption": "ਗਾਈਡ ਪੂਰਾ ਪੰਨਾ ਉੱਚੀ ਆਵਾਜ਼ ਵਿੱਚ ਪੜ੍ਹਦੀ ਹੈ। ਤੁਸੀਂ ਰੋਕ ਸਕਦੇ ਹੋ, ਮੁੜ ਚਲਾ ਸਕਦੇ ਹੋ, ਬੰਦ ਕਰ ਸਕਦੇ ਹੋ, ਜਾਂ ਕਿਸੇ ਵੀ ਹਿੱਸੇ 'ਤੇ ਜਾ ਸਕਦੇ ਹੋ।",
        "btn_play": "▶ ਸ਼ੁਰੂ ਤੋਂ ਚਲਾਓ", "btn_pause": "⏸ ਰੋਕੋ", "btn_resume": "⏯ ਮੁੜ ਚਲਾਓ", "btn_stop": "⏹ ਬੰਦ ਕਰੋ",
        "jump": "ਜਾਂ ਕਿਸੇ ਹਿੱਸੇ 'ਤੇ ਜਾਓ:", "press_play": "ਗਾਈਡ ਸੁਣਨ ਲਈ ▶ ਦਬਾਓ।",
        "st_speaking": "ਬੋਲ ਰਹੀ ਹੈ: {t} ({i} / {n})", "st_done": "ਖ਼ਤਮ। ਦੁਬਾਰਾ ਸੁਣਨ ਲਈ ▶ ਦਬਾਓ।",
        "st_paused": "ਰੁਕ ਗਿਆ ਹੈ। ਜਾਰੀ ਰੱਖਣ ਲਈ ਮੁੜ ਚਲਾਓ ਦਬਾਓ।", "st_resumed": "ਜਾਰੀ ਹੈ...",
        "st_stopped": "ਬੰਦ ਹੋ ਗਿਆ। ਮੁੜ ਸ਼ੁਰੂ ਕਰਨ ਲਈ ▶ ਦਬਾਓ।",
        "no_voice": "ਤੁਹਾਡੇ ਡਿਵਾਈਸ ਵਿੱਚ ਇਸ ਭਾਸ਼ਾ ਦੀ ਆਵਾਜ਼ ਨਹੀਂ ਹੈ, ਇਸ ਲਈ ਗਾਈਡ ਲਿਖਤ ਵਿੱਚ ਦਿਖਾਈ ਜਾ ਰਹੀ ਹੈ। Chrome ਜਾਂ Edge ਅਜ਼ਮਾਓ, ਜਾਂ ਅੰਗਰੇਜ਼ੀ ਚੁਣੋ।",
        "part": "ਹਿੱਸਾ",
        "s_big": "1. ਵੱਡੀ ਤਸਵੀਰ", "s_match": "2. ਕੀ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਸ਼ੇਅਰ ਭਾਅ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ?",
        "s_vs": "3. VADER ਅਤੇ AI: ਖ਼ਬਰਾਂ ਪੜ੍ਹਨ ਦੇ ਦੋ ਤਰੀਕੇ", "s_charts": "4. ਚਾਰਟ",
        "s_headlines": "5. ਤਾਜ਼ਾ ਸੁਰਖ਼ੀਆਂ, ਸਮਝਾਈਆਂ ਗਈਆਂ", "s_verdict": "6. ਅੰਤਿਮ ਫ਼ੈਸਲਾ",
        "lbl_company": "ਕੰਪਨੀ", "lbl_days": "ਵਿਸ਼ਲੇਸ਼ਿਤ ਵਪਾਰ ਦਿਨ", "lbl_price": "ਤਾਜ਼ਾ ਬੰਦ ਭਾਅ",
        "note_days": "ਉਹ ਦਿਨ ਜਿਨ੍ਹਾਂ ਵਿੱਚ ਖ਼ਬਰ ਅਤੇ ਸ਼ੇਅਰ ਭਾਅ ਦੋਵੇਂ ਹਨ", "note_price": "ਡੇਟਾ ਵਿੱਚ ਸਭ ਤੋਂ ਤਾਜ਼ਾ ਭਾਅ",
        "match_title": "ਇਹ ਅੰਕੜੇ ਕਿਵੇਂ ਪੜ੍ਹਨੇ ਹਨ",
        "match_body": "ਹਰ ਅੰਕੜਾ ਇੱਕ <b>ਸਹਿ-ਸੰਬੰਧ</b> ਹੈ, ਜੋ <b>-1 ਤੋਂ +1</b> ਤੱਕ ਹੁੰਦਾ ਹੈ। <b>+1 ਦੇ ਨੇੜੇ</b>: ਚੰਗੀਆਂ ਖ਼ਬਰਾਂ ਅਤੇ ਵਧਦੇ ਭਾਅ ਇਕੱਠੇ ਹੁੰਦੇ ਹਨ। <b>-1 ਦੇ ਨੇੜੇ</b>: ਉਹ ਉਲਟ ਦਿਸ਼ਾ ਵਿੱਚ ਚੱਲਦੇ ਹਨ। <b>0 ਦੇ ਨੇੜੇ</b>: ਕੋਈ ਸਾਫ਼ ਪੈਟਰਨ ਨਹੀਂ। ਡੇਟਾ ਸਿਰਫ਼ ਕੁਝ ਦਰਜਨ ਦਿਨਾਂ ਦਾ ਹੈ, ਇਸ ਲਈ ਹਰ ਅੰਕੜੇ ਨੂੰ ਇਸ਼ਾਰਾ ਸਮਝੋ, ਸਬੂਤ ਨਹੀਂ।",
        "same_day": "ਉਸੇ ਦਿਨ", "next_day": "ਅਗਲੇ ਦਿਨ",
        "q_same": "ਕੀ ਮਾਹੌਲ ਉਸੇ ਦਿਨ ਦੀ ਭਾਅ ਚਾਲ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ?",
        "q_next": "ਕੀ ਅੱਜ ਦਾ ਮਾਹੌਲ ਕੱਲ੍ਹ ਦੀ ਭਾਅ ਚਾਲ ਦਾ ਅੰਦਾਜ਼ਾ ਦਿੰਦਾ ਹੈ?",
        "p_none": "ਕੋਈ ਸਾਫ਼ ਪੈਟਰਨ ਨਹੀਂ।", "p_weak": "ਕਮਜ਼ੋਰ ਪੈਟਰਨ:", "p_mod": "ਦਰਮਿਆਨਾ ਪੈਟਰਨ:", "p_strong": "ਮਜ਼ਬੂਤ ਪੈਟਰਨ:",
        "p_up": "ਚੰਗੀਆਂ ਖ਼ਬਰਾਂ ਅਕਸਰ ਵਧਦੇ ਭਾਅ ਨਾਲ ਜਾਂਦੀਆਂ ਹਨ।", "p_down": "ਨਕਾਰਾਤਮਕ ਖ਼ਬਰਾਂ ਅਕਸਰ ਡਿੱਗਦੇ ਭਾਅ ਨਾਲ ਜਾਂਦੀਆਂ ਹਨ।",
        "simple_title": "ਸਰਲ ਵਿਚਾਰ",
        "simple_body": "ਸੋਚੋ ਕਿ ਦੋ ਲੋਕ ਇੱਕੋ ਖ਼ਬਰ ਪੜ੍ਹ ਰਹੇ ਹਨ। <b>ਪਹਿਲਾ ਵਿਅਕਤੀ</b> ਚੰਗੇ ਅਤੇ ਮਾੜੇ ਸ਼ਬਦਾਂ ਦੀ ਸੂਚੀ ਲੈ ਕੇ ਗਿਣਦਾ ਹੈ। <b>ਦੂਜਾ ਵਿਅਕਤੀ</b> ਇੱਕ ਵਿਸ਼ਲੇਸ਼ਕ ਹੈ ਜੋ ਪੂਰੀ ਕਹਾਣੀ ਪੜ੍ਹ ਕੇ ਪੁੱਛਦਾ ਹੈ: ਕੀ ਇਹ ਸ਼ੇਅਰ ਭਾਅ ਲਈ ਚੰਗਾ ਹੈ ਜਾਂ ਮਾੜਾ? VADER ਪਹਿਲਾ ਵਿਅਕਤੀ ਹੈ। AI ਦੂਜਾ ਹੈ।",
        "vader_title": "🟣 VADER: ਸ਼ਬਦ ਗਿਣਨ ਵਾਲਾ",
        "vader_body": "ਇੱਕ ਮੁਫ਼ਤ ਅਤੇ ਤੇਜ਼ ਸੰਦ, ਜਿਸ ਕੋਲ ਸ਼ਬਦਾਂ ਦੀ ਸੂਚੀ ਹੈ। <i>ਵਾਧਾ, ਰਿਕਾਰਡ, ਜਿੱਤ</i> ਵਰਗੇ ਸ਼ਬਦ ਸਕਾਰਾਤਮਕ ਅੰਕ ਦਿੰਦੇ ਹਨ। <i>ਘਾਟਾ, ਮੁਕੱਦਮਾ, ਗਿਰਾਵਟ</i> ਵਰਗੇ ਸ਼ਬਦ ਨਕਾਰਾਤਮਕ ਅੰਕ ਦਿੰਦੇ ਹਨ। ਇਹ ਕਹਾਣੀ ਦਾ ਮਤਲਬ ਨਹੀਂ ਸਮਝਦਾ। ਇਹ ਸਾਰੇ 90 ਦਿਨ ਕਵਰ ਕਰਦਾ ਹੈ।",
        "ai_title": "🟠 AI: ਕਹਾਣੀ ਪੜ੍ਹਨ ਵਾਲਾ",
        "ai_body": "ਇੱਕ ਵੱਡਾ ਭਾਸ਼ਾ ਮਾਡਲ, ਜਿਸਨੂੰ ਬਹੁਤ ਸਾਰੇ ਲਿਖਤੀ ਪਾਠ 'ਤੇ ਸਿਖਲਾਈ ਦਿੱਤੀ ਗਈ ਹੈ। ਇਹ ਹਰ ਸੁਰਖ਼ੀ ਪੜ੍ਹ ਕੇ ਸੋਚਦਾ ਹੈ ਕਿ ਸ਼ੇਅਰ ਭਾਅ 'ਤੇ ਇਸਦਾ ਕੀ ਅਸਰ ਹੋ ਸਕਦਾ ਹੈ। ਇਹ ਸੰਦਰਭ ਸਮਝਦਾ ਹੈ, ਇਸ ਲਈ ਚੰਗੀ ਲੱਗਦੀ ਪਰ ਲੁਕੀ ਮਾੜੀ ਖ਼ਬਰ ਫੜ ਸਕਦਾ ਹੈ। ਇਹ ਹੌਲੀ ਹੈ, ਇਸ ਲਈ ਹਰ ਕੰਪਨੀ ਦੇ ਤਾਜ਼ਾ 50 ਲੇਖ ਕਵਰ ਕਰਦਾ ਹੈ।",
        "ex_title": "ਇਸ ਪ੍ਰੋਜੈਕਟ ਦੀ ਇੱਕ ਅਸਲੀ ਉਦਾਹਰਣ",
        "ex_body": "ਸੁਰਖ਼ੀ <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER ਕਹਿੰਦਾ ਹੈ +0.88 (ਬਹੁਤ ਸਕਾਰਾਤਮਕ)</b>, ਕਿਉਂਕਿ ਇਹ <i>rise</i> ਅਤੇ <i>gains</i> ਦੇਖਦਾ ਹੈ।<br>🟠 <b>AI ਕਹਿੰਦਾ ਹੈ -0.20 (ਥੋੜ੍ਹਾ ਨਕਾਰਾਤਮਕ)</b>, ਕਿਉਂਕਿ ਨਤੀਜਿਆਂ ਤੋਂ ਪਹਿਲਾਂ ਦਾ ਉਛਾਲ Apple ਲਈ ਅਨਿਸ਼ਚਿਤਤਾ ਦਾ ਇਸ਼ਾਰਾ ਹੋ ਸਕਦਾ ਹੈ।<br>VADER ਸ਼ਬਦ ਪੜ੍ਹਦਾ ਹੈ। AI ਅਰਥ ਪੜ੍ਹਦਾ ਹੈ।",
        "cannot_title": "ਇਹ ਐਪ ਕੀ ਦੱਸ ਸਕਦੀ ਹੈ ਅਤੇ ਕੀ ਨਹੀਂ",
        "cannot_body": "ਇਹ ਐਪ <b>ਖ਼ਬਰਾਂ ਦੇ ਸ਼ਬਦ</b> ਅਤੇ <b>ਪੁਰਾਣੇ ਸ਼ੇਅਰ ਭਾਅ</b> ਪੜ੍ਹਦੀ ਹੈ। ਇਹ ਮੁਨਾਫ਼ਾ, ਕਰਜ਼ਾ, ਯੋਜਨਾਵਾਂ ਜਾਂ ਵਿਆਪਕ ਬਾਜ਼ਾਰ ਨਹੀਂ ਦੇਖ ਸਕਦੀ। ਇਸ ਲਈ ਇਹ ਨਹੀਂ ਦੱਸ ਸਕਦੀ ਕਿ ਖ਼ਰੀਦਣਾ ਹੈ ਜਾਂ ਵੇਚਣਾ। ਇਹ ਸਿਰਫ਼ ਦਿਖਾਉਂਦੀ ਹੈ ਕਿ ਅਤੀਤ ਵਿੱਚ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਭਾਅ ਚਾਲ ਨਾਲ ਕਿੰਨਾ ਮੇਲ ਖਾਂਦਾ ਰਿਹਾ, ਅਤੇ ਦੋਵੇਂ ਤਰੀਕੇ ਕਿੰਨੇ ਸਹਿਮਤ ਹਨ।",
        "split_title": "6a. ਖ਼ਬਰਾਂ ਕਿੰਨੀਆਂ ਸਕਾਰਾਤਮਕ ਜਾਂ ਨਕਾਰਾਤਮਕ ਰਹੀਆਂ ਹਨ",
        "vader_bars": "🟣 VADER (ਸ਼ਬਦ ਗਿਣਤੀ, ਸਾਰੇ ਦਿਨ)", "ai_bars": "🟠 AI (ਕਹਾਣੀ ਪੜ੍ਹਨ ਵਾਲਾ, ਤਾਜ਼ਾ ਲੇਖ)",
        "pos": "😊 ਸਕਾਰਾਤਮਕ ਦਿਨ", "neu": "😐 ਨਿਰਪੱਖ ਦਿਨ", "neg": "😟 ਨਕਾਰਾਤਮਕ ਦਿਨ",
        "agree_title": "6b. ਕੀ ਦੋਵੇਂ ਤਰੀਕੇ ਸਹਿਮਤ ਹਨ?",
        "agree_help": "ਉਹਨਾਂ ਲੇਖਾਂ ਦਾ ਹਿੱਸਾ ਜਿੱਥੇ ਦੋਵੇਂ ਤਰੀਕੇ ਇੱਕੋ ਲੇਬਲ ਦਿੰਦੇ ਹਨ। ਜਿੰਨਾ ਘੱਟ, ਓਨਾ ਜ਼ਿਆਦਾ ਅਸਹਿਮਤੀ।",
        "ev_title": "6c. ਕੀ ਸਬੂਤ ਹੈ ਕਿ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਅਗਲੇ ਦਿਨ ਦਾ ਅੰਦਾਜ਼ਾ ਦਿੰਦਾ ਹੈ?",
        "ev_caption": "ਸਬੂਤ ਦੀ ਤਾਕਤ: {v}% (0% = ਕੋਈ ਨਹੀਂ, 100% = ਪੂਰਾ ਅਤੇ ਭਰੋਸੇਮੰਦ ਪੈਟਰਨ)",
        "ev_low": "ਖ਼ਰੀਦ ਜਾਂ ਵੇਚ ਦੇ ਫ਼ੈਸਲੇ ਲਈ ਖ਼ਬਰਾਂ ਦੇ ਮਾਹੌਲ 'ਤੇ ਭਰੋਸਾ ਕਰਨ ਲਈ ਕਾਫ਼ੀ ਸਬੂਤ ਨਹੀਂ ਹੈ।",
        "ev_mid": "ਕਮਜ਼ੋਰ ਤੋਂ ਦਰਮਿਆਨਾ ਸਬੂਤ। ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਇੱਕ ਛੋਟਾ ਇਨਪੁੱਟ ਹੋ ਸਕਦਾ ਹੈ, ਇਕੱਲਾ ਆਧਾਰ ਨਹੀਂ।",
        "ev_high": "ਸਬੂਤ ਮਜ਼ਬੂਤ ਹੈ, ਪਰ ਨਮੂਨਾ ਅਜੇ ਵੀ ਛੋਟਾ ਹੈ। ਹੋਰ ਖੋਜ ਨਾਲ ਪੁਸ਼ਟੀ ਕਰੋ।",
        "ev_note": "ਇਹ ਤਾਕਤ ਅਗਲੇ ਦਿਨ ਦੇ ਸਹਿ-ਸੰਬੰਧਾਂ ਤੋਂ ਆਉਂਦੀ ਹੈ, ਜੋ ਛੋਟੇ ਅਤੇ ਕੁਝ ਦਿਨਾਂ 'ਤੇ ਅਧਾਰਤ ਹਨ। ਅਤੀਤ ਦੇ ਪੈਟਰਨ ਸ਼ੇਅਰ ਭਾਅ ਵਿੱਚ ਭਰੋਸੇ ਨਾਲ ਦੁਹਰਾਏ ਨਹੀਂ ਜਾਂਦੇ।",
        "verdict_label": "ਫ਼ੈਸਲਾ",
        "check_title": "ਤੁਹਾਡੀ ਫ਼ੈਸਲਾ ਸੂਚੀ",
        "check_body": "ਖ਼ਰੀਦ ਜਾਂ ਵੇਚ ਤੋਂ ਪਹਿਲਾਂ: 1. ਕੰਪਨੀ ਦੀਆਂ ਆਪਣੀਆਂ ਰਿਪੋਰਟਾਂ ਪੜ੍ਹੋ। 2. ਇਸਦਾ ਮੁਨਾਫ਼ਾ, ਕਰਜ਼ਾ ਅਤੇ ਯੋਜਨਾਵਾਂ ਦੇਖੋ। 3. ਸੋਚੋ ਕਿ ਤੁਸੀਂ ਕਿੰਨਾ ਘਾਟਾ ਝੱਲ ਸਕਦੇ ਹੋ। 4. ਕਿਸੇ ਯੋਗ ਵਿੱਤੀ ਸਲਾਹਕਾਰ ਨਾਲ ਗੱਲ ਕਰੋ।",
        "disclaimer": "ਇਹ ਵਿੱਤੀ ਸਲਾਹ ਨਹੀਂ ਹੈ। ਇਹ ਐਪ ਤੁਹਾਨੂੰ ਕੋਈ ਸ਼ੇਅਰ ਖ਼ਰੀਦਣ, ਵੇਚਣ ਜਾਂ ਰੱਖਣ ਲਈ ਨਹੀਂ ਕਹਿੰਦੀ।",
        "sp_welcome": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਜੀ ਆਇਆਂ ਨੂੰ। ਮੈਂ ਤੁਹਾਡੀ ਗਾਈਡ ਹਾਂ। ਆਓ ਮਿਲ ਕੇ ਇੱਕ ਸਧਾਰਨ ਸਵਾਲ ਵੇਖੀਏ। ਕੀ {name} ਬਾਰੇ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਉਸਦੇ ਸ਼ੇਅਰ ਭਾਅ ਦੀ ਚਾਲ ਨਾਲ ਮੇਲ ਖਾਂਦਾ ਹੈ? ਸਾਡੇ ਕੋਲ {days} ਵਪਾਰ ਦਿਨਾਂ ਦਾ ਡੇਟਾ ਹੈ। ਤਾਜ਼ਾ ਬੰਦ ਭਾਅ {price} ਡਾਲਰ ਹੈ।",
        "sp_vader": "ਪਹਿਲਾਂ VADER ਨੂੰ ਸਮਝੀਏ। ਇਸਨੂੰ ਸ਼ਬਦ ਗਿਣਨ ਵਾਲਾ ਸਮਝੋ। ਇਸ ਕੋਲ ਸ਼ਬਦਾਂ ਦੀ ਸੂਚੀ ਹੈ, ਅਤੇ ਹਰ ਸ਼ਬਦ ਦਾ ਮਾਹੌਲ ਸਕੋਰ ਹੈ। ਵਾਧਾ ਅਤੇ ਰਿਕਾਰਡ ਸਕਾਰਾਤਮਕ ਹਨ। ਘਾਟਾ ਅਤੇ ਮੁਕੱਦਮਾ ਨਕਾਰਾਤਮਕ ਹਨ। ਇਹ ਤੇਜ਼ ਅਤੇ ਮੁਫ਼ਤ ਹੈ, ਪਰ ਕਹਾਣੀ ਦਾ ਮਤਲਬ ਨਹੀਂ ਸਮਝਦਾ।",
        "sp_ai": "ਹੁਣ AI। ਇਹ ਇੱਕ ਵੱਡਾ ਭਾਸ਼ਾ ਮਾਡਲ ਹੈ, ਜਿਸਨੂੰ ਬਹੁਤ ਸਾਰੇ ਲਿਖਤੀ ਪਾਠ 'ਤੇ ਸਿਖਲਾਈ ਦਿੱਤੀ ਗਈ ਹੈ। ਇਹ ਹਰ ਸੁਰਖ਼ੀ ਨੂੰ ਇੱਕ ਮਨੁੱਖੀ ਵਿਸ਼ਲੇਸ਼ਕ ਵਾਂਗ ਪੜ੍ਹਦਾ ਹੈ, ਅਤੇ ਪੁੱਛਦਾ ਹੈ ਕਿ ਸ਼ੇਅਰ ਭਾਅ 'ਤੇ ਇਸਦਾ ਕੀ ਅਸਰ ਹੋ ਸਕਦਾ ਹੈ। ਇਹ ਸੰਦਰਭ ਸਮਝਦਾ ਹੈ, ਪਰ ਹੌਲੀ ਹੈ, ਇਸ ਲਈ ਇਹ ਤਾਜ਼ਾ {n} ਲੇਖ ਪੜ੍ਹਦਾ ਹੈ।",
        "sp_example": "ਇੱਕ ਉਦਾਹਰਣ ਲਓ। ਸੁਰਖ਼ੀ ਕਹਿੰਦੀ ਹੈ: Asia stocks rise as tech gains ahead of Apple results। VADER ਇਸਨੂੰ ਪਲੱਸ 0.88 ਦਿੰਦਾ ਹੈ, ਬਹੁਤ ਸਕਾਰਾਤਮਕ, ਕਿਉਂਕਿ ਇਹ rise ਅਤੇ gains ਦੇਖਦਾ ਹੈ। AI ਇਸਨੂੰ ਮਾਇਨਸ 0.20 ਦਿੰਦਾ ਹੈ, ਥੋੜ੍ਹਾ ਨਕਾਰਾਤਮਕ, ਕਿਉਂਕਿ ਨਤੀਜਿਆਂ ਤੋਂ ਪਹਿਲਾਂ ਦਾ ਉਛਾਲ ਅਨਿਸ਼ਚਿਤਤਾ ਹੋ ਸਕਦਾ ਹੈ। VADER ਸ਼ਬਦ ਪੜ੍ਹਦਾ ਹੈ। AI ਅਰਥ ਪੜ੍ਹਦਾ ਹੈ।",
        "sp_same": "ਹੁਣ {name} ਲਈ ਉਸੇ ਦਿਨ ਦੇ ਅੰਕੜੇ। VADER ਦਾ ਸਹਿ-ਸੰਬੰਧ {vn} ਹੈ। {vt} AI ਦਾ ਸਹਿ-ਸੰਬੰਧ {an} ਹੈ। {at}",
        "sp_next": "ਹੁਣ ਅਗਲੇ ਦਿਨ ਦੇ ਅੰਕੜੇ। VADER ਦਾ ਸਹਿ-ਸੰਬੰਧ {vn} ਹੈ। {vt} AI ਦਾ ਸਹਿ-ਸੰਬੰਧ {an} ਹੈ। {at}",
        "sp_charts": "ਉੱਪਰਲਾ ਚਾਰਟ ਖ਼ਬਰਾਂ ਦਾ ਮਾਹੌਲ ਦਿਖਾਉਂਦਾ ਹੈ। ਜਾਮਨੀ ਲਾਈਨ VADER ਹੈ। ਸੰਤਰੀ ਬਿੰਦੀਆਂ AI ਹਨ। ਲਾਲ ਦਾ ਮਤਲਬ ਨਕਾਰਾਤਮਕ। ਹੇਠਲਾ ਚਾਰਟ ਹਰੀ ਲਾਈਨ ਵਿੱਚ ਸ਼ੇਅਰ ਭਾਅ ਦਿਖਾਉਂਦਾ ਹੈ, ਅਤੇ ਜਿਹੜੇ ਦਿਨ ਭਾਅ ਡਿੱਗਿਆ ਉਨ੍ਹਾਂ 'ਤੇ ਲਾਲ ਬਿੰਦੀਆਂ ਹਨ।",
        "sp_headlines": "ਚਾਰਟਾਂ ਦੇ ਹੇਠਾਂ ਤਾਜ਼ਾ ਸੁਰਖ਼ੀਆਂ ਦੀ ਸਾਰਣੀ ਹੈ, ਜਿਸ ਵਿੱਚ ਹਰ ਖ਼ਬਰ ਲਈ AI ਦਾ ਮਾਹੌਲ ਅਤੇ ਉਸਦਾ ਕਾਰਨ ਹੈ।",
        "sp_verdict": "ਹੁਣ {name} ਦਾ ਅੰਤਿਮ ਫ਼ੈਸਲਾ। VADER ਅਨੁਸਾਰ {vs}। AI ਅਨੁਸਾਰ {as_}। {ag} ਅਗਲੇ ਦਿਨ ਦਾ ਇਸ਼ਾਰਾ ਦੇਣ ਦਾ ਸਬੂਤ {ev} ਪ੍ਰਤੀਸ਼ਤ ਹੈ। {evt} ਇਹ ਐਪ ਮੁਨਾਫ਼ਾ, ਕਰਜ਼ਾ ਜਾਂ ਯੋਜਨਾਵਾਂ ਨਹੀਂ ਦੇਖ ਸਕਦੀ। ਕਿਸੇ ਵੀ ਫ਼ੈਸਲੇ ਤੋਂ ਪਹਿਲਾਂ ਯੋਗ ਵਿੱਤੀ ਸਲਾਹਕਾਰ ਨਾਲ ਗੱਲ ਕਰੋ।",
        "sp_note": "ਯਾਦ ਰੱਖੋ, ਇਹ ਇੱਕ ਵਿਦਿਆਰਥੀ ਪ੍ਰੋਜੈਕਟ ਹੈ। ਇਹ ਛੋਟੇ ਨਮੂਨੇ ਵਿੱਚ ਪੈਟਰਨ ਦਿਖਾਉਂਦਾ ਹੈ। ਇਹ ਸਾਬਤ ਨਹੀਂ ਕਰਦਾ ਕਿ ਖ਼ਬਰਾਂ ਭਾਅ ਹਿਲਾਉਂਦੀਆਂ ਹਨ, ਅਤੇ ਇਹ ਵਿੱਤੀ ਸਲਾਹ ਨਹੀਂ ਹੈ।",
        "w_agree": "ਦੋਵੇਂ ਤਰੀਕੇ ਲਗਭਗ {a} ਪ੍ਰਤੀਸ਼ਤ ਲੇਖਾਂ 'ਤੇ ਸਹਿਮਤ ਹਨ।",
        "w_no_agree": "ਦੋਵਾਂ ਤਰੀਕਿਆਂ ਦੀ ਤੁਲਨਾ ਲਈ ਕਾਫ਼ੀ AI ਡੇਟਾ ਨਹੀਂ ਹੈ।",
        "w_split": "{p} ਪ੍ਰਤੀਸ਼ਤ ਸਕਾਰਾਤਮਕ, {n} ਪ੍ਰਤੀਸ਼ਤ ਨਿਰਪੱਖ, ਅਤੇ {g} ਪ੍ਰਤੀਸ਼ਤ ਨਕਾਰਾਤਮਕ।",
        "w_no_data": "ਅਜੇ ਡੇਟਾ ਨਹੀਂ", "w_plus": "ਪਲੱਸ", "w_minus": "ਮਾਇਨਸ",
    },
    "ta": {
        "app_title": "நிதிச் செய்தி உணர்வு பகுப்பாய்வி",
        "hero": "ஒரு நிறுவனத்தின் செய்திகளின் மனநிலை அதன் பங்கு விலை நகர்வுடன் பொருந்துகிறதா? இந்தச் செயலி ஐந்து பெரிய தொழில்நுட்ப நிறுவனங்களுக்கு இரண்டு வெவ்வேறு முறைகளில் இதைச் சரிபார்க்கிறது.",
        "sb_company": "நிறுவனத்தைத் தேர்ந்தெடுக்கவும்", "sb_how_title": "இந்தச் செயலியை எப்படிப் பயன்படுத்துவது",
        "sb_how": "1. ஒரு நிறுவனத்தைத் தேர்ந்தெடுக்கவும்.\n2. உங்கள் மொழியைத் தேர்ந்தெடுக்கவும்.\n3. வழிகாட்டியைக் கேட்க ▶ அழுத்தவும்.\n4. கீழே உள்ள எண்கள், விளக்கப்படங்கள், முடிவைப் படிக்கவும்.",
        "voice_title": "🔊 வழிகாட்டியைக் கேளுங்கள்",
        "voice_caption": "வழிகாட்டி பக்கத்தை சத்தமாகப் படிக்கும். நீங்கள் இடைநிறுத்தலாம், தொடரலாம், நிறுத்தலாம், அல்லது எந்தப் பகுதிக்கும் செல்லலாம்.",
        "btn_play": "▶ தொடக்கத்திலிருந்து இயக்கு", "btn_pause": "⏸ இடைநிறுத்து", "btn_resume": "⏯ தொடர்", "btn_stop": "⏹ நிறுத்து",
        "jump": "அல்லது ஒரு பகுதிக்குச் செல்லவும்:", "press_play": "வழிகாட்டியைக் கேட்க ▶ அழுத்தவும்.",
        "st_speaking": "பேசுகிறது: {t} ({i} / {n})", "st_done": "முடிந்தது. மீண்டும் கேட்க ▶ அழுத்தவும்.",
        "st_paused": "இடைநிறுத்தப்பட்டது. தொடர தொடர் அழுத்தவும்.", "st_resumed": "தொடர்கிறது...",
        "st_stopped": "நிறுத்தப்பட்டது. மீண்டும் தொடங்க ▶ அழுத்தவும்.",
        "no_voice": "இந்த மொழிக்கான குரல் உங்கள் சாதனத்தில் இல்லை, எனவே வழிகாட்டி உரையாகக் காட்டப்படுகிறது. Chrome அல்லது Edge முயற்சிக்கவும், அல்லது ஆங்கிலத்தைத் தேர்ந்தெடுக்கவும்.",
        "part": "பகுதி",
        "s_big": "1. பெரிய படம்", "s_match": "2. செய்தி மனநிலை பங்கு விலையுடன் பொருந்துகிறதா?",
        "s_vs": "3. VADER மற்றும் AI: செய்திகளைப் படிக்கும் இரண்டு வழிகள்", "s_charts": "4. விளக்கப்படங்கள்",
        "s_headlines": "5. சமீபத்திய தலைப்புச் செய்திகள், விளக்கத்துடன்", "s_verdict": "6. இறுதி முடிவு",
        "lbl_company": "நிறுவனம்", "lbl_days": "பகுப்பாய்வு செய்யப்பட்ட வர்த்தக நாட்கள்", "lbl_price": "சமீபத்திய முடிவு விலை",
        "note_days": "செய்தியும் பங்கு விலையும் இரண்டும் உள்ள நாட்கள்", "note_price": "தரவில் மிகச் சமீபத்திய விலை",
        "match_title": "இந்த எண்களை எப்படிப் படிப்பது",
        "match_body": "ஒவ்வொரு எண்ணும் ஒரு <b>தொடர்பு</b> மதிப்பு, இது <b>-1 முதல் +1 வரை</b> இருக்கும். <b>+1 க்கு அருகில்</b>: நல்ல செய்தியும் உயரும் விலையும் ஒன்றாக நிகழும். <b>-1 க்கு அருகில்</b>: அவை எதிர் திசையில் நகரும். <b>0 க்கு அருகில்</b>: தெளிவான வடிவம் இல்லை. தரவு சில டஜன் நாட்களுக்கு மட்டுமே, எனவே ஒவ்வொரு எண்ணையும் ஒரு குறிப்பாகக் கருதுங்கள், ஆதாரமாக அல்ல.",
        "same_day": "அதே நாள்", "next_day": "அடுத்த நாள்",
        "q_same": "அதே நாளின் விலை நகர்வுடன் மனநிலை பொருந்துகிறதா?",
        "q_next": "இன்றைய மனநிலை நாளைய விலை நகர்வைக் கணிக்கிறதா?",
        "p_none": "தெளிவான வடிவம் இல்லை.", "p_weak": "பலவீனமான வடிவம்:", "p_mod": "நடுத்தர வடிவம்:", "p_strong": "வலுவான வடிவம்:",
        "p_up": "நல்ல செய்தி பொதுவாக உயரும் விலையுடன் செல்கிறது.", "p_down": "எதிர்மறைச் செய்தி பொதுவாக சரியும் விலையுடன் செல்கிறது.",
        "simple_title": "எளிய கருத்து",
        "simple_body": "ஒரே செய்தியை இரண்டு பேர் படிப்பதாகக் கற்பனை செய்யுங்கள். <b>முதல் நபர்</b> மகிழ்ச்சியான மற்றும் சோகமான வார்த்தைகளின் பட்டியலை வைத்து எண்ணுகிறார். <b>இரண்டாவது நபர்</b> முழுக் கதையையும் படித்து, இது பங்கு விலைக்கு நல்லதா கெட்டதா என்று கேட்கும் ஒரு ஆய்வாளர். VADER முதல் நபர். AI இரண்டாவது நபர்.",
        "vader_title": "🟣 VADER: சொற்களை எண்ணும் கருவி",
        "vader_body": "வார்த்தைகளின் அகராதியுடன் கூடிய இலவசமான, வேகமான கருவி. <i>லாபம், சாதனை, வெற்றி</i> போன்ற சொற்கள் நேர்மறைப் புள்ளிகளைத் தரும். <i>நஷ்டம், வழக்கு, வீழ்ச்சி</i> போன்ற சொற்கள் எதிர்மறைப் புள்ளிகளைத் தரும். கதையின் அர்த்தம் இதற்குப் புரியாது. இது 90 நாட்களையும் உள்ளடக்கும்.",
        "ai_title": "🟠 AI: கதையைப் படிக்கும் வாசகர்",
        "ai_body": "மிகப் பெரிய அளவிலான உரையில் பயிற்சி பெற்ற ஒரு பெரிய மொழி மாதிரி. ஒவ்வொரு தலைப்புச் செய்தியையும் படித்து, இது பங்கு விலையை எப்படிப் பாதிக்கலாம் என்று யோசிக்கிறது. இது சூழலைப் புரிந்துகொள்கிறது, எனவே நல்லதாகத் தோன்றும் ஆனால் மறைந்துள்ள கெட்ட செய்தியைக் கண்டறியலாம். இது மெதுவானது, எனவே ஒவ்வொரு நிறுவனத்துக்கும் சமீபத்திய 50 கட்டுரைகளை மட்டுமே உள்ளடக்கும்.",
        "ex_title": "இந்தத் திட்டத்திலிருந்து ஒரு உண்மையான எடுத்துக்காட்டு",
        "ex_body": "தலைப்பு <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER சொல்வது +0.88 (மிகவும் நேர்மறை)</b>, ஏனெனில் அது <i>rise</i> மற்றும் <i>gains</i> ஐப் பார்க்கிறது.<br>🟠 <b>AI சொல்வது -0.20 (சற்று எதிர்மறை)</b>, ஏனெனில் முடிவுகளுக்கு முன் உயர்வு Apple-க்கு நிச்சயமற்ற தன்மையைக் குறிக்கலாம்.<br>VADER சொற்களைப் படிக்கிறது. AI அர்த்தத்தைப் படிக்கிறது.",
        "cannot_title": "இந்தச் செயலி எதைச் சொல்ல முடியும், எதைச் சொல்ல முடியாது",
        "cannot_body": "இந்தச் செயலி <b>செய்தி வார்த்தைகளையும்</b> <b>கடந்தகால பங்கு விலைகளையும்</b> படிக்கிறது. லாபம், கடன், திட்டங்கள் அல்லது பரந்த சந்தையை இதனால் பார்க்க முடியாது. எனவே வாங்கலாமா விற்கலாமா என்று இது சொல்ல முடியாது. கடந்த காலத்தில் செய்தி மனநிலை விலை நகர்வுடன் எவ்வளவு பொருந்தியது, இரண்டு முறைகளும் எவ்வளவு ஒத்துப்போகின்றன என்பதை மட்டுமே இது காட்டுகிறது.",
        "split_title": "6a. செய்திகள் எவ்வளவு நேர்மறையாகவோ எதிர்மறையாகவோ இருந்தன",
        "vader_bars": "🟣 VADER (சொல் எண்ணிக்கை, எல்லா நாட்களும்)", "ai_bars": "🟠 AI (கதை வாசகர், சமீபத்திய கட்டுரைகள்)",
        "pos": "😊 நேர்மறை நாட்கள்", "neu": "😐 நடுநிலை நாட்கள்", "neg": "😟 எதிர்மறை நாட்கள்",
        "agree_title": "6b. இரண்டு முறைகளும் ஒத்துப்போகின்றனவா?",
        "agree_help": "இரண்டு முறைகளும் ஒரே லேபிளைத் தரும் கட்டுரைகளின் பங்கு. இது குறைவாக இருந்தால், அவை அதிகம் வேறுபடுகின்றன.",
        "ev_title": "6c. செய்தி மனநிலை அடுத்த நாளைக் கணிக்கிறது என்பதற்கான ஆதாரம் எவ்வளவு வலிமையானது?",
        "ev_caption": "ஆதார வலிமை: {v}% (0% = எதுவும் இல்லை, 100% = முழுமையான, நம்பகமான வடிவம்)",
        "ev_low": "வாங்க அல்லது விற்க முடிவெடுக்க செய்தி மனநிலையை நம்புவதற்குப் போதுமான ஆதாரம் இல்லை.",
        "ev_mid": "பலவீனம் முதல் நடுத்தரம் வரையிலான ஆதாரம். செய்தி மனநிலை ஒரு சிறிய உள்ளீடாக இருக்கலாம், ஒரே அடிப்படையாக அல்ல.",
        "ev_high": "ஆதாரம் வலுவானது, ஆனால் மாதிரி இன்னும் சிறியது. பிற ஆய்வுகளுடன் உறுதிப்படுத்துங்கள்.",
        "ev_note": "இந்த வலிமை அடுத்த நாள் தொடர்பு மதிப்புகளிலிருந்து வருகிறது. அவை சிறியவை, சில நாட்களை மட்டுமே அடிப்படையாகக் கொண்டவை. கடந்த கால வடிவங்கள் பங்கு விலைகளில் நம்பகமாகத் திரும்புவதில்லை.",
        "verdict_label": "முடிவு",
        "check_title": "உங்கள் முடிவுப் பட்டியல்",
        "check_body": "வாங்க அல்லது விற்பதற்கு முன்: 1. நிறுவனத்தின் சொந்த அறிக்கைகளைப் படியுங்கள். 2. அதன் லாபம், கடன், திட்டங்களைப் பாருங்கள். 3. நீங்கள் எவ்வளவு நஷ்டத்தைத் தாங்க முடியும் என்று யோசியுங்கள். 4. தகுதியான நிதி ஆலோசகருடன் பேசுங்கள்.",
        "disclaimer": "இது நிதி ஆலோசனை அல்ல. எந்தப் பங்கையும் வாங்க, விற்க அல்லது வைத்திருக்க இந்தச் செயலி சொல்லவில்லை.",
        "sp_welcome": "வணக்கம், வரவேற்கிறேன். நான் உங்கள் வழிகாட்டி. ஒரு எளிய கேள்வியை ஒன்றாகப் பார்ப்போம். {name} பற்றிய செய்திகளின் மனநிலை அதன் பங்கு விலை நகர்வுடன் பொருந்துகிறதா? எங்களிடம் {days} வர்த்தக நாட்களின் தரவு உள்ளது. சமீபத்திய முடிவு விலை {price} டாலர்.",
        "sp_vader": "முதலில் VADER ஐப் புரிந்துகொள்ளுவோம். இது ஒரு சொல் எண்ணும் கருவி என்று நினையுங்கள். இதில் சொற்களின் பட்டியல் உள்ளது, ஒவ்வொரு சொல்லுக்கும் ஒரு மனநிலை மதிப்பெண் உண்டு. லாபம், சாதனை ஆகியவை நேர்மறை. நஷ்டம், வழக்கு ஆகியவை எதிர்மறை. இது வேகமானது, இலவசமானது, ஆனால் கதையின் அர்த்தம் இதற்குப் புரியாது.",
        "sp_ai": "இப்போது AI. இது ஒரு பெரிய மொழி மாதிரி, மிகப் பெரிய உரையில் பயிற்சி பெற்ற நிரல். ஒவ்வொரு தலைப்புச் செய்தியையும் ஒரு மனித ஆய்வாளரைப் போல படித்து, பங்கு விலையில் இது என்ன தாக்கம் ஏற்படுத்தலாம் என்று கேட்கிறது. இது சூழலைப் புரிந்துகொள்கிறது, ஆனால் மெதுவானது, எனவே சமீபத்திய {n} கட்டுரைகளைப் படிக்கிறது.",
        "sp_example": "ஓர் எடுத்துக்காட்டைப் பார்ப்போம். தலைப்பு சொல்கிறது: Asia stocks rise as tech gains ahead of Apple results. VADER இதற்கு பிளஸ் 0.88 தருகிறது, மிகவும் நேர்மறை, ஏனெனில் rise மற்றும் gains ஐப் பார்க்கிறது. AI இதற்கு மைனஸ் 0.20 தருகிறது, சற்று எதிர்மறை, ஏனெனில் முடிவுகளுக்கு முன் உயர்வு நிச்சயமற்ற தன்மையாக இருக்கலாம். VADER சொற்களைப் படிக்கிறது. AI அர்த்தத்தைப் படிக்கிறது.",
        "sp_same": "இப்போது {name} க்கான அதே நாள் எண்கள். VADER-இன் தொடர்பு {vn}. {vt} AI-இன் தொடர்பு {an}. {at}",
        "sp_next": "இப்போது அடுத்த நாள் எண்கள். VADER-இன் தொடர்பு {vn}. {vt} AI-இன் தொடர்பு {an}. {at}",
        "sp_charts": "மேலே உள்ள விளக்கப்படம் செய்தி மனநிலையைக் காட்டுகிறது. ஊதா கோடு VADER. ஆரஞ்சுப் புள்ளிகள் AI. சிவப்பு எதிர்மறையைக் குறிக்கும். கீழே உள்ள விளக்கப்படம் பச்சைக் கோட்டில் பங்கு விலையைக் காட்டுகிறது, விலை சரிந்த நாட்களில் சிவப்புப் புள்ளிகள் உள்ளன.",
        "sp_headlines": "விளக்கப்படங்களுக்குக் கீழே சமீபத்திய தலைப்புச் செய்திகளின் அட்டவணை உள்ளது. ஒவ்வொரு செய்திக்கும் AI-இன் மனநிலையும் அதன் காரணமும் உள்ளன.",
        "sp_verdict": "இப்போது {name} க்கான இறுதி முடிவு. VADER படி {vs}. AI படி {as_}. {ag} அடுத்த நாளைக் கணிக்கிறது என்பதற்கான ஆதாரம் {ev} சதவீதம். {evt} இந்தச் செயலி லாபம், கடன், திட்டங்களைப் பார்க்க முடியாது. எந்த முடிவுக்கு முன்பும் தகுதியான நிதி ஆலோசகருடன் பேசுங்கள்.",
        "sp_note": "நினைவில் கொள்ளுங்கள், இது ஒரு மாணவர் திட்டம். இது சிறிய மாதிரியில் வடிவங்களைக் காட்டுகிறது. செய்திகள் விலையை நகர்த்துகின்றன என்பதை இது நிரூபிக்காது, இது நிதி ஆலோசனையும் அல்ல.",
        "w_agree": "இரண்டு முறைகளும் சுமார் {a} சதவீதக் கட்டுரைகளில் ஒத்துப்போகின்றன.",
        "w_no_agree": "இரண்டு முறைகளையும் ஒப்பிட போதுமான AI தரவு இல்லை.",
        "w_split": "{p} சதவீதம் நேர்மறை, {n} சதவீதம் நடுநிலை, {g} சதவீதம் எதிர்மறை.",
        "w_no_data": "இன்னும் தரவு இல்லை", "w_plus": "பிளஸ்", "w_minus": "மைனஸ்",
    },
    "te": {
        "app_title": "ఆర్థిక వార్తల భావన విశ్లేషకుడు",
        "hero": "ఒక కంపెనీ వార్తల మూడ్ దాని షేరు ధర కదలికతో సరిపోతుందా? ఈ యాప్ ఐదు పెద్ద టెక్ కంపెనీల కోసం రెండు వేర్వేరు పద్ధతుల్లో దీన్ని పరిశీలిస్తుంది.",
        "sb_company": "కంపెనీని ఎంచుకోండి", "sb_how_title": "ఈ యాప్‌ను ఎలా ఉపయోగించాలి",
        "sb_how": "1. ఒక కంపెనీని ఎంచుకోండి.\n2. మీ భాషను ఎంచుకోండి.\n3. గైడ్ వినడానికి ▶ నొక్కండి.\n4. కింద ఉన్న సంఖ్యలు, చార్టులు, తీర్పును చదవండి.",
        "voice_title": "🔊 గైడ్ వినండి",
        "voice_caption": "గైడ్ మొత్తం పేజీని బిగ్గరగా చదివి వినిపిస్తుంది. మీరు ఆపవచ్చు, తిరిగి ప్రారంభించవచ్చు, ఆపివేయవచ్చు, లేదా ఏ భాగానికైనా వెళ్లవచ్చు.",
        "btn_play": "▶ మొదటి నుండి ప్లే చేయండి", "btn_pause": "⏸ ఆపు", "btn_resume": "⏯ కొనసాగించు", "btn_stop": "⏹ ఆపివేయి",
        "jump": "లేదా ఒక భాగానికి వెళ్లండి:", "press_play": "గైడ్ వినడానికి ▶ నొక్కండి.",
        "st_speaking": "మాట్లాడుతోంది: {t} ({i} / {n})", "st_done": "పూర్తయింది. మళ్ళీ వినడానికి ▶ నొక్కండి.",
        "st_paused": "ఆపబడింది. కొనసాగించడానికి కొనసాగించు నొక్కండి.", "st_resumed": "కొనసాగుతోంది...",
        "st_stopped": "ఆపివేయబడింది. మళ్ళీ ప్రారంభించడానికి ▶ నొక్కండి.",
        "no_voice": "ఈ భాషకు మీ పరికరంలో స్వరం లేదు, అందుకే గైడ్ టెక్స్ట్‌గా చూపబడుతోంది. Chrome లేదా Edge ప్రయత్నించండి, లేదా ఇంగ్లీష్ ఎంచుకోండి.",
        "part": "భాగం",
        "s_big": "1. పెద్ద చిత్రం", "s_match": "2. వార్తల మూడ్ షేరు ధరతో సరిపోతుందా?",
        "s_vs": "3. VADER మరియు AI: వార్తలు చదివే రెండు పద్ధతులు", "s_charts": "4. చార్టులు",
        "s_headlines": "5. తాజా ముఖ్యాంశాలు, వివరణతో", "s_verdict": "6. తుది తీర్పు",
        "lbl_company": "కంపెనీ", "lbl_days": "విశ్లేషించిన ట్రేడింగ్ రోజులు", "lbl_price": "తాజా ముగింపు ధర",
        "note_days": "వార్త మరియు షేరు ధర రెండూ ఉన్న రోజులు", "note_price": "డేటాలో అత్యంత తాజా ధర",
        "match_title": "ఈ సంఖ్యలను ఎలా చదవాలి",
        "match_body": "ప్రతి సంఖ్య ఒక <b>సహసంబంధం</b>, ఇది <b>-1 నుండి +1</b> వరకు ఉంటుంది. <b>+1 కి దగ్గరగా</b>: మంచి వార్తలు, పెరుగుతున్న ధరలు కలిసి జరుగుతాయి. <b>-1 కి దగ్గరగా</b>: అవి వ్యతిరేక దిశలో కదులుతాయి. <b>0 కి దగ్గరగా</b>: స్పష్టమైన నమూనా లేదు. డేటా కొన్ని డజన్ల రోజులకే ఉంది, కాబట్టి ప్రతి సంఖ్యను ఒక సూచనగా చూడండి, రుజువుగా కాదు.",
        "same_day": "అదే రోజు", "next_day": "మరుసటి రోజు",
        "q_same": "అదే రోజు ధర కదలికతో మూడ్ సరిపోతుందా?",
        "q_next": "ఈ రోజు మూడ్ రేపటి ధర కదలికను సూచిస్తుందా?",
        "p_none": "స్పష్టమైన నమూనా లేదు.", "p_weak": "బలహీన నమూనా:", "p_mod": "మధ్యస్థ నమూనా:", "p_strong": "బలమైన నమూనా:",
        "p_up": "మంచి వార్తలు సాధారణంగా పెరుగుతున్న ధరలతో కలిసి వస్తాయి.", "p_down": "ప్రతికూల వార్తలు సాధారణంగా పడిపోతున్న ధరలతో కలిసి వస్తాయి.",
        "simple_title": "సరళమైన ఆలోచన",
        "simple_body": "ఒకే వార్తను ఇద్దరు వ్యక్తులు చదువుతున్నారని ఊహించుకోండి. <b>మొదటి వ్యక్తి</b> సంతోషకరమైన, బాధాకరమైన పదాల జాబితాతో లెక్కిస్తాడు. <b>రెండవ వ్యక్తి</b> మొత్తం కథను చదివి, ఇది షేరు ధరకు మంచిదా చెడ్డదా అని అడిగే విశ్లేషకుడు. VADER మొదటి వ్యక్తి. AI రెండవ వ్యక్తి.",
        "vader_title": "🟣 VADER: పదాలు లెక్కించేది",
        "vader_body": "పదాల నిఘంటువుతో కూడిన ఉచితమైన, వేగవంతమైన సాధనం. <i>లాభం, రికార్డు, విజయం</i> వంటి పదాలు సానుకూల పాయింట్లు ఇస్తాయి. <i>నష్టం, కేసు, పతనం</i> వంటి పదాలు ప్రతికూల పాయింట్లు ఇస్తాయి. ఇది కథ అర్థాన్ని అర్థం చేసుకోదు. ఇది మొత్తం 90 రోజులను కవర్ చేస్తుంది.",
        "ai_title": "🟠 AI: కథను చదివే పాఠకుడు",
        "ai_body": "భారీ మొత్తంలో టెక్స్ట్‌పై శిక్షణ పొందిన ఒక పెద్ద భాషా నమూనా. ప్రతి ముఖ్యాంశాన్ని చదివి, ఇది షేరు ధరను ఎలా ప్రభావితం చేయగలదో ఆలోచిస్తుంది. ఇది సందర్భాన్ని అర్థం చేసుకుంటుంది, కాబట్టి మంచిగా కనిపించే కానీ దాగి ఉన్న చెడు వార్తను పట్టుకోగలదు. ఇది నెమ్మదిగా ఉంటుంది, కాబట్టి ప్రతి కంపెనీకి తాజా 50 కథనాలను మాత్రమే కవర్ చేస్తుంది.",
        "ex_title": "ఈ ప్రాజెక్ట్ నుండి ఒక నిజమైన ఉదాహరణ",
        "ex_body": "ముఖ్యాంశం <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER చెబుతుంది +0.88 (చాలా సానుకూలం)</b>, ఎందుకంటే అది <i>rise</i> మరియు <i>gains</i> చూస్తుంది.<br>🟠 <b>AI చెబుతుంది -0.20 (కొంచెం ప్రతికూలం)</b>, ఎందుకంటే ఫలితాలకు ముందు పెరుగుదల Apple కి అనిశ్చితిని సూచించవచ్చు.<br>VADER పదాలను చదువుతుంది. AI అర్థాన్ని చదువుతుంది.",
        "cannot_title": "ఈ యాప్ ఏమి చెప్పగలదు, ఏమి చెప్పలేదు",
        "cannot_body": "ఈ యాప్ <b>వార్తల పదాలను</b> మరియు <b>గత షేరు ధరలను</b> చదువుతుంది. లాభాలు, అప్పులు, ప్రణాళికలు లేదా విస్తృత మార్కెట్‌ను ఇది చూడలేదు. కాబట్టి కొనాలా అమ్మాలా అని ఇది చెప్పలేదు. గతంలో వార్తల మూడ్ ధర కదలికలతో ఎంతవరకు సరిపోయిందో, రెండు పద్ధతులు ఎంత అంగీకరిస్తాయో మాత్రమే ఇది చూపిస్తుంది.",
        "split_title": "6a. వార్తలు ఎంత సానుకూలంగా లేదా ప్రతికూలంగా ఉన్నాయి",
        "vader_bars": "🟣 VADER (పద లెక్కింపు, అన్ని రోజులు)", "ai_bars": "🟠 AI (కథ పాఠకుడు, తాజా కథనాలు)",
        "pos": "😊 సానుకూల రోజులు", "neu": "😐 తటస్థ రోజులు", "neg": "😟 ప్రతికూల రోజులు",
        "agree_title": "6b. రెండు పద్ధతులు అంగీకరిస్తాయా?",
        "agree_help": "రెండు పద్ధతులు ఒకే లేబుల్ ఇచ్చే కథనాల వాటా. ఇది తక్కువగా ఉంటే, అవి ఎక్కువగా విభేదిస్తాయి.",
        "ev_title": "6c. వార్తల మూడ్ మరుసటి రోజును అంచనా వేస్తుందనడానికి సాక్ష్యం ఎంత బలంగా ఉంది?",
        "ev_caption": "సాక్ష్యం బలం: {v}% (0% = ఏమీ లేదు, 100% = పూర్తిగా నమ్మదగిన నమూనా)",
        "ev_low": "కొనడానికి లేదా అమ్మడానికి నిర్ణయం తీసుకోవడానికి వార్తల మూడ్‌పై ఆధారపడేంత సాక్ష్యం లేదు.",
        "ev_mid": "బలహీనం నుండి మధ్యస్థ సాక్ష్యం. వార్తల మూడ్ ఒక చిన్న ఇన్‌పుట్ కావచ్చు, ఏకైక ఆధారం కాదు.",
        "ev_high": "సాక్ష్యం బలంగా ఉంది, కానీ నమూనా ఇంకా చిన్నది. ఇతర పరిశోధనతో ధృవీకరించండి.",
        "ev_note": "ఈ బలం మరుసటి రోజు సహసంబంధాల నుండి వస్తుంది, అవి చిన్నవి మరియు కొన్ని రోజులపై ఆధారపడినవి. గత నమూనాలు షేరు ధరలలో నమ్మకంగా పునరావృతం కావు.",
        "verdict_label": "తీర్పు",
        "check_title": "మీ నిర్ణయ జాబితా",
        "check_body": "కొనడానికి లేదా అమ్మడానికి ముందు: 1. కంపెనీ సొంత నివేదికలు చదవండి. 2. దాని లాభాలు, అప్పులు, ప్రణాళికలు చూడండి. 3. మీరు ఎంత నష్టాన్ని భరించగలరో ఆలోచించండి. 4. అర్హత కలిగిన ఆర్థిక సలహాదారుతో మాట్లాడండి.",
        "disclaimer": "ఇది ఆర్థిక సలహా కాదు. ఏ షేరు కొనాలి, అమ్మాలి లేదా ఉంచుకోవాలి అని ఈ యాప్ చెప్పదు.",
        "sp_welcome": "నమస్కారం, స్వాగతం. నేను మీ గైడ్‌ని. కలిసి ఒక సరళమైన ప్రశ్నను చూద్దాం. {name} గురించిన వార్తల మూడ్ దాని షేరు ధర కదలికతో సరిపోతుందా? మా దగ్గర {days} ట్రేడింగ్ రోజుల డేటా ఉంది. తాజా ముగింపు ధర {price} డాలర్లు.",
        "sp_vader": "ముందుగా VADER ని అర్థం చేసుకుందాం. దీన్ని పదాలను లెక్కించే సాధనంగా భావించండి. దీనికి పదాల జాబితా ఉంది, ప్రతి పదానికి ఒక మూడ్ స్కోరు ఉంది. లాభం, రికార్డు సానుకూలం. నష్టం, కేసు ప్రతికూలం. ఇది వేగంగా, ఉచితంగా ఉంటుంది, కానీ కథ అర్థాన్ని అర్థం చేసుకోదు.",
        "sp_ai": "ఇప్పుడు AI. ఇది భారీ టెక్స్ట్‌పై శిక్షణ పొందిన ఒక పెద్ద భాషా నమూనా. ప్రతి ముఖ్యాంశాన్ని మానవ విశ్లేషకుడిలా చదివి, షేరు ధరపై దీని ప్రభావం ఏమిటి అని అడుగుతుంది. ఇది సందర్భాన్ని అర్థం చేసుకుంటుంది, కానీ నెమ్మదిగా ఉంటుంది, కాబట్టి తాజా {n} కథనాలను చదువుతుంది.",
        "sp_example": "ఒక ఉదాహరణ చూద్దాం. ముఖ్యాంశం ఇలా చెబుతుంది: Asia stocks rise as tech gains ahead of Apple results. VADER దీనికి ప్లస్ 0.88 ఇస్తుంది, చాలా సానుకూలం, ఎందుకంటే అది rise మరియు gains చూస్తుంది. AI దీనికి మైనస్ 0.20 ఇస్తుంది, కొంచెం ప్రతికూలం, ఎందుకంటే ఫలితాలకు ముందు పెరుగుదల అనిశ్చితి కావచ్చు. VADER పదాలను చదువుతుంది. AI అర్థాన్ని చదువుతుంది.",
        "sp_same": "ఇప్పుడు {name} కోసం అదే రోజు సంఖ్యలు. VADER సహసంబంధం {vn}. {vt} AI సహసంబంధం {an}. {at}",
        "sp_next": "ఇప్పుడు మరుసటి రోజు సంఖ్యలు. VADER సహసంబంధం {vn}. {vt} AI సహసంబంధం {an}. {at}",
        "sp_charts": "పైన ఉన్న చార్టు వార్తల మూడ్ చూపిస్తుంది. ఊదా గీత VADER. నారింజ చుక్కలు AI. ఎరుపు అంటే ప్రతికూలం. కింద ఉన్న చార్టు ఆకుపచ్చ గీతలో షేరు ధరను చూపిస్తుంది, ధర పడిపోయిన రోజుల్లో ఎరుపు చుక్కలు ఉంటాయి.",
        "sp_headlines": "చార్టుల కింద ఇటీవలి ముఖ్యాంశాల పట్టిక ఉంది. ప్రతి వార్తకు AI మూడ్ మరియు దాని కారణం ఉన్నాయి.",
        "sp_verdict": "ఇప్పుడు {name} కోసం తుది తీర్పు. VADER ప్రకారం {vs}. AI ప్రకారం {as_}. {ag} మరుసటి రోజును అంచనా వేస్తుందనే సాక్ష్యం {ev} శాతం. {evt} ఈ యాప్ లాభాలు, అప్పులు, ప్రణాళికలు చూడలేదు. ఏ నిర్ణయానికి ముందైనా అర్హత కలిగిన ఆర్థిక సలహాదారుతో మాట్లాడండి.",
        "sp_note": "గుర్తుంచుకోండి, ఇది ఒక విద్యార్థి ప్రాజెక్ట్. ఇది చిన్న నమూనాలో నమూనాలను చూపుతుంది. వార్తలు ధరలను కదిలిస్తాయని ఇది నిరూపించదు, ఇది ఆర్థిక సలహా కూడా కాదు.",
        "w_agree": "రెండు పద్ధతులు సుమారు {a} శాతం కథనాలపై అంగీకరిస్తాయి.",
        "w_no_agree": "రెండు పద్ధతులను పోల్చడానికి తగిన AI డేటా లేదు.",
        "w_split": "{p} శాతం సానుకూలం, {n} శాతం తటస్థం, మరియు {g} శాతం ప్రతికూలం.",
        "w_no_data": "ఇంకా డేటా లేదు", "w_plus": "ప్లస్", "w_minus": "మైనస్",
    },
    "kn": {
        "app_title": "ಆರ್ಥಿಕ ಸುದ್ದಿ ಭಾವನಾ ವಿಶ್ಲೇಷಕ",
        "hero": "ಒಂದು ಕಂಪನಿಯ ಸುದ್ದಿಗಳ ಮನೋಭಾವವು ಅದರ ಷೇರು ಬೆಲೆಯ ಚಲನೆಗೆ ಹೊಂದುತ್ತದೆಯೇ? ಈ ಆ್ಯಪ್ ಐದು ದೊಡ್ಡ ತಂತ್ರಜ್ಞಾನ ಕಂಪನಿಗಳಿಗೆ ಎರಡು ವಿಭಿನ್ನ ವಿಧಾನಗಳಲ್ಲಿ ಇದನ್ನು ಪರಿಶೀಲಿಸುತ್ತದೆ.",
        "sb_company": "ಕಂಪನಿಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "sb_how_title": "ಈ ಆ್ಯಪ್ ಅನ್ನು ಹೇಗೆ ಬಳಸುವುದು",
        "sb_how": "1. ಒಂದು ಕಂಪನಿಯನ್ನು ಆಯ್ಕೆಮಾಡಿ.\n2. ನಿಮ್ಮ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ.\n3. ಮಾರ್ಗದರ್ಶಿಯನ್ನು ಕೇಳಲು ▶ ಒತ್ತಿ.\n4. ಕೆಳಗಿನ ಸಂಖ್ಯೆಗಳು, ಚಾರ್ಟ್‌ಗಳು ಮತ್ತು ತೀರ್ಮಾನವನ್ನು ಓದಿ.",
        "voice_title": "🔊 ಮಾರ್ಗದರ್ಶಿಯನ್ನು ಕೇಳಿ",
        "voice_caption": "ಮಾರ್ಗದರ್ಶಿ ಇಡೀ ಪುಟವನ್ನು ಜೋರಾಗಿ ಓದುತ್ತದೆ. ನೀವು ವಿರಾಮ, ಮುಂದುವರಿಕೆ, ನಿಲ್ಲಿಸುವಿಕೆ ಮಾಡಬಹುದು ಅಥವಾ ಯಾವುದೇ ಭಾಗಕ್ಕೆ ಹೋಗಬಹುದು.",
        "btn_play": "▶ ಆರಂಭದಿಂದ ಪ್ಲೇ ಮಾಡಿ",
        "btn_pause": "⏸ ವಿರಾಮ",
        "btn_resume": "⏯ ಮುಂದುವರಿಸಿ",
        "btn_stop": "⏹ ನಿಲ್ಲಿಸಿ",
        "jump": "ಅಥವಾ ಒಂದು ಭಾಗಕ್ಕೆ ಹೋಗಿ:",
        "press_play": "ಮಾರ್ಗದರ್ಶಿಯನ್ನು ಕೇಳಲು ▶ ಒತ್ತಿ.",
        "st_speaking": "ಮಾತನಾಡುತ್ತಿದೆ: {t} ({i} / {n})",
        "st_done": "ಮುಗಿದಿದೆ. ಮತ್ತೆ ಕೇಳಲು ▶ ಒತ್ತಿ.",
        "st_paused": "ವಿರಾಮಗೊಳಿಸಲಾಗಿದೆ. ಮುಂದುವರಿಸಲು ಮುಂದುವರಿಸಿ ಒತ್ತಿ.",
        "st_resumed": "ಮುಂದುವರಿಯುತ್ತಿದೆ...",
        "st_stopped": "ನಿಲ್ಲಿಸಲಾಗಿದೆ. ಮತ್ತೆ ಆರಂಭಿಸಲು ▶ ಒತ್ತಿ.",
        "no_voice": "ಈ ಭಾಷೆಯ ಧ್ವನಿ ನಿಮ್ಮ ಸಾಧನದಲ್ಲಿ ಇಲ್ಲ, ಆದ್ದರಿಂದ ಮಾರ್ಗದರ್ಶಿ ಪಠ್ಯವಾಗಿ ತೋರಿಸಲಾಗುತ್ತಿದೆ. Chrome ಅಥವಾ Edge ಪ್ರಯತ್ನಿಸಿ, ಅಥವಾ ಇಂಗ್ಲಿಷ್ ಆಯ್ಕೆಮಾಡಿ.",
        "part": "ಭಾಗ",
        "s_big": "1. ಒಟ್ಟಾರೆ ಚಿತ್ರಣ",
        "s_match": "2. ಸುದ್ದಿಯ ಮನೋಭಾವ ಷೇರು ಬೆಲೆಗೆ ಹೊಂದುತ್ತದೆಯೇ?",
        "s_vs": "3. VADER ಮತ್ತು AI: ಸುದ್ದಿ ಓದುವ ಎರಡು ವಿಧಾನಗಳು",
        "s_charts": "4. ಚಾರ್ಟ್‌ಗಳು",
        "s_headlines": "5. ಇತ್ತೀಚಿನ ಶೀರ್ಷಿಕೆಗಳು, ವಿವರಣೆಯೊಂದಿಗೆ",
        "s_verdict": "6. ಅಂತಿಮ ತೀರ್ಮಾನ",
        "lbl_company": "ಕಂಪನಿ",
        "lbl_days": "ವಿಶ್ಲೇಷಿಸಿದ ವಹಿವಾಟು ದಿನಗಳು",
        "lbl_price": "ಇತ್ತೀಚಿನ ಮುಕ್ತಾಯ ಬೆಲೆ",
        "note_days": "ಸುದ್ದಿ ಮತ್ತು ಷೇರು ಬೆಲೆ ಎರಡೂ ಇರುವ ದಿನಗಳು",
        "note_price": "ಡೇಟಾದಲ್ಲಿ ಇತ್ತೀಚಿನ ಬೆಲೆ",
        "match_title": "ಈ ಸಂಖ್ಯೆಗಳನ್ನು ಹೇಗೆ ಓದಬೇಕು",
        "match_body": "ಪ್ರತಿ ಸಂಖ್ಯೆಯು <b>ಸಹಸಂಬಂಧ</b> ಆಗಿದೆ, ಇದು <b>-1 ರಿಂದ +1</b> ವರೆಗೆ ಇರುತ್ತದೆ. <b>+1 ಕ್ಕೆ ಹತ್ತಿರ</b>: ಒಳ್ಳೆಯ ಸುದ್ದಿ ಮತ್ತು ಏರುತ್ತಿರುವ ಬೆಲೆ ಒಟ್ಟಿಗೆ ಬರುತ್ತವೆ. <b>-1 ಕ್ಕೆ ಹತ್ತಿರ</b>: ಅವು ವಿರುದ್ಧ ದಿಕ್ಕಿನಲ್ಲಿ ಚಲಿಸುತ್ತವೆ. <b>0 ಕ್ಕೆ ಹತ್ತಿರ</b>: ಸ್ಪಷ್ಟ ಮಾದರಿ ಇಲ್ಲ. ಡೇಟಾ ಕೆಲವು ಡಜನ್ ದಿನಗಳದು ಮಾತ್ರ, ಆದ್ದರಿಂದ ಪ್ರತಿ ಸಂಖ್ಯೆಯನ್ನು ಸುಳಿವಾಗಿ ನೋಡಿ, ಸಾಕ್ಷಿಯಾಗಿ ಅಲ್ಲ.",
        "same_day": "ಅದೇ ದಿನ",
        "next_day": "ಮರುದಿನ",
        "q_same": "ಅದೇ ದಿನದ ಬೆಲೆ ಚಲನೆಗೆ ಮನೋಭಾವ ಹೊಂದುತ್ತದೆಯೇ?",
        "q_next": "ಇಂದಿನ ಮನೋಭಾವ ನಾಳಿನ ಬೆಲೆ ಚಲನೆಯನ್ನು ಸೂಚಿಸುತ್ತದೆಯೇ?",
        "p_none": "ಸ್ಪಷ್ಟ ಮಾದರಿ ಇಲ್ಲ.",
        "p_weak": "ದುರ್ಬಲ ಮಾದರಿ:",
        "p_mod": "ಮಧ್ಯಮ ಮಾದರಿ:",
        "p_strong": "ಬಲವಾದ ಮಾದರಿ:",
        "p_up": "ಒಳ್ಳೆಯ ಸುದ್ದಿ ಸಾಮಾನ್ಯವಾಗಿ ಏರುತ್ತಿರುವ ಬೆಲೆಯೊಂದಿಗೆ ಹೋಗುತ್ತದೆ.",
        "p_down": "ನಕಾರಾತ್ಮಕ ಸುದ್ದಿ ಸಾಮಾನ್ಯವಾಗಿ ಇಳಿಯುತ್ತಿರುವ ಬೆಲೆಯೊಂದಿಗೆ ಹೋಗುತ್ತದೆ.",
        "simple_title": "ಸರಳ ಕಲ್ಪನೆ",
        "simple_body": "ಒಂದೇ ಸುದ್ದಿಯನ್ನು ಇಬ್ಬರು ಓದುತ್ತಿದ್ದಾರೆ ಎಂದು ಊಹಿಸಿ. <b>ಮೊದಲ ವ್ಯಕ್ತಿ</b> ಸಂತೋಷ ಮತ್ತು ದುಃಖದ ಪದಗಳ ಪಟ್ಟಿಯನ್ನು ಹೊಂದಿದ್ದು ಎಣಿಸುತ್ತಾನೆ. <b>ಎರಡನೇ ವ್ಯಕ್ತಿ</b> ಇಡೀ ಕಥೆಯನ್ನು ಓದಿ, ಇದು ಷೇರು ಬೆಲೆಗೆ ಒಳ್ಳೆಯದೇ ಕೆಟ್ಟದ್ದೇ ಎಂದು ಕೇಳುವ ವಿಶ್ಲೇಷಕ. VADER ಮೊದಲ ವ್ಯಕ್ತಿ. AI ಎರಡನೆಯವರು.",
        "vader_title": "🟣 VADER: ಪದ ಎಣಿಸುವ ಸಾಧನ",
        "vader_body": "ಪದಗಳ ನಿಘಂಟು ಇರುವ ಉಚಿತ, ವೇಗದ ಸಾಧನ. <i>ಲಾಭ, ದಾಖಲೆ, ಗೆಲುವು</i> ಮುಂತಾದ ಪದಗಳು ಧನಾತ್ಮಕ ಅಂಕಗಳನ್ನು ನೀಡುತ್ತವೆ. <i>ನಷ್ಟ, ಮೊಕದ್ದಮೆ, ಕುಸಿತ</i> ಮುಂತಾದ ಪದಗಳು ಋಣಾತ್ಮಕ ಅಂಕಗಳನ್ನು ನೀಡುತ್ತವೆ. ಇದಕ್ಕೆ ಕಥೆಯ ಅರ್ಥ ಅರ್ಥವಾಗುವುದಿಲ್ಲ. ಇದು ಎಲ್ಲಾ 90 ದಿನಗಳನ್ನು ಒಳಗೊಳ್ಳುತ್ತದೆ.",
        "ai_title": "🟠 AI: ಕಥೆ ಓದುವ ಓದುಗ",
        "ai_body": "ಅಪಾರ ಪಠ್ಯದ ಮೇಲೆ ತರಬೇತಿ ಪಡೆದ ದೊಡ್ಡ ಭಾಷಾ ಮಾದರಿ. ಪ್ರತಿ ಶೀರ್ಷಿಕೆಯನ್ನು ಓದಿ, ಇದು ಷೇರು ಬೆಲೆಯ ಮೇಲೆ ಏನು ಪರಿಣಾಮ ಬೀರಬಹುದು ಎಂದು ಯೋಚಿಸುತ್ತದೆ. ಇದು ಸಂದರ್ಭವನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತದೆ, ಆದ್ದರಿಂದ ಒಳ್ಳೆಯದಂತೆ ಕಾಣುವ ಆದರೆ ಅಡಗಿರುವ ಕೆಟ್ಟ ಸುದ್ದಿಯನ್ನು ಗುರುತಿಸಬಲ್ಲದು. ಇದು ನಿಧಾನ, ಆದ್ದರಿಂದ ಪ್ರತಿ ಕಂಪನಿಯ ಇತ್ತೀಚಿನ 50 ಲೇಖನಗಳನ್ನು ಮಾತ್ರ ಒಳಗೊಳ್ಳುತ್ತದೆ.",
        "ex_title": "ಈ ಪ್ರಾಜೆಕ್ಟ್‌ನಿಂದ ಒಂದು ನೈಜ ಉದಾಹರಣೆ",
        "ex_body": "ಶೀರ್ಷಿಕೆ <i>Asia stocks rise as tech gains ahead of Apple results</i>:<br>🟣 <b>VADER ಹೇಳುತ್ತದೆ +0.88 (ತುಂಬಾ ಧನಾತ್ಮಕ)</b>, ಏಕೆಂದರೆ ಅದು <i>rise</i> ಮತ್ತು <i>gains</i> ನೋಡುತ್ತದೆ.<br>🟠 <b>AI ಹೇಳುತ್ತದೆ -0.20 (ಸ್ವಲ್ಪ ಋಣಾತ್ಮಕ)</b>, ಏಕೆಂದರೆ ಫಲಿತಾಂಶಗಳಿಗೂ ಮುಂಚಿನ ಏರಿಕೆ Apple ಗೆ ಅನಿಶ್ಚಿತತೆಯ ಸೂಚನೆ ಆಗಿರಬಹುದು.<br>VADER ಪದಗಳನ್ನು ಓದುತ್ತದೆ. AI ಅರ್ಥವನ್ನು ಓದುತ್ತದೆ.",
        "cannot_title": "ಈ ಆ್ಯಪ್ ಏನು ಹೇಳಬಲ್ಲದು ಮತ್ತು ಏನು ಹೇಳಲಾರದು",
        "cannot_body": "ಈ ಆ್ಯಪ್ <b>ಸುದ್ದಿ ಪದಗಳನ್ನು</b> ಮತ್ತು <b>ಹಿಂದಿನ ಷೇರು ಬೆಲೆಗಳನ್ನು</b> ಓದುತ್ತದೆ. ಲಾಭ, ಸಾಲ, ಯೋಜನೆಗಳು ಅಥವಾ ವಿಶಾಲ ಮಾರುಕಟ್ಟೆಯನ್ನು ಇದು ನೋಡಲಾರದು. ಆದ್ದರಿಂದ ಖರೀದಿಸಬೇಕೆ ಮಾರಬೇಕೆ ಎಂದು ಅದು ಹೇಳಲಾರದು. ಹಿಂದೆ ಸುದ್ದಿಯ ಮನೋಭಾವ ಬೆಲೆ ಚಲನೆಗೆ ಎಷ್ಟು ಹೊಂದಿತ್ತು, ಮತ್ತು ಎರಡು ವಿಧಾನಗಳು ಎಷ್ಟು ಒಪ್ಪುತ್ತವೆ ಎಂಬುದನ್ನು ಮಾತ್ರ ಇದು ತೋರಿಸುತ್ತದೆ.",
        "split_title": "6a. ಸುದ್ದಿಗಳು ಎಷ್ಟು ಧನಾತ್ಮಕ ಅಥವಾ ಋಣಾತ್ಮಕವಾಗಿವೆ",
        "vader_bars": "🟣 VADER (ಪದ ಎಣಿಕೆ, ಎಲ್ಲಾ ದಿನಗಳು)",
        "ai_bars": "🟠 AI (ಕಥೆ ಓದುವ ಓದುಗ, ಇತ್ತೀಚಿನ ಲೇಖನಗಳು)",
        "pos": "😊 ಧನಾತ್ಮಕ ದಿನಗಳು",
        "neu": "😐 ತಟಸ್ಥ ದಿನಗಳು",
        "neg": "😟 ಋಣಾತ್ಮಕ ದಿನಗಳು",
        "agree_title": "6b. ಎರಡು ವಿಧಾನಗಳು ಒಪ್ಪುತ್ತವೆಯೇ?",
        "agree_help": "ಎರಡೂ ವಿಧಾನಗಳು ಒಂದೇ ಲೇಬಲ್ ನೀಡುವ ಲೇಖನಗಳ ಪಾಲು. ಇದು ಕಡಿಮೆ ಇದ್ದರೆ, ಅವು ಹೆಚ್ಚು ಭಿನ್ನವಾಗಿವೆ.",
        "ev_title": "6c. ಸುದ್ದಿ ಮನೋಭಾವ ನಾಳೆಯನ್ನು ಊಹಿಸುತ್ತದೆ ಎಂಬುದಕ್ಕೆ ಸಾಕ್ಷಿ ಎಷ್ಟು ಬಲವಾಗಿದೆ?",
        "ev_caption": "ಸಾಕ್ಷಿಯ ಬಲ: {v}% (0% = ಏನೂ ಇಲ್ಲ, 100% = ಸಂಪೂರ್ಣ, ವಿಶ್ವಾಸಾರ್ಹ ಮಾದರಿ)",
        "ev_low": "ಖರೀದಿ ಅಥವಾ ಮಾರಾಟದ ನಿರ್ಧಾರಕ್ಕೆ ಸುದ್ದಿ ಮನೋಭಾವವನ್ನು ಬಳಸಲು ಸಾಕಷ್ಟು ಸಾಕ್ಷಿ ಇಲ್ಲ.",
        "ev_mid": "ದುರ್ಬಲದಿಂದ ಮಧ್ಯಮ ಸಾಕ್ಷಿ. ಸುದ್ದಿ ಮನೋಭಾವ ಒಂದು ಸಣ್ಣ ಒಳಹರಿವಾಗಬಹುದು, ಏಕೈಕ ಆಧಾರವಲ್ಲ.",
        "ev_high": "ಸಾಕ್ಷಿ ಬಲವಾಗಿದೆ, ಆದರೆ ಮಾದರಿ ಇನ್ನೂ ಚಿಕ್ಕದು. ಬೇರೆ ಸಂಶೋಧನೆಯೊಂದಿಗೆ ದೃಢಪಡಿಸಿ.",
        "ev_note": "ಈ ಬಲ ಮರುದಿನದ ಸಹಸಂಬಂಧಗಳಿಂದ ಬರುತ್ತದೆ, ಅವು ಚಿಕ್ಕವು ಮತ್ತು ಕೆಲವೇ ದಿನಗಳ ಆಧಾರಿತ. ಹಿಂದಿನ ಮಾದರಿಗಳು ಷೇರು ಬೆಲೆಗಳಲ್ಲಿ ವಿಶ್ವಾಸಾರ್ಹವಾಗಿ ಪುನರಾವರ್ತನೆಯಾಗುವುದಿಲ್ಲ.",
        "verdict_label": "ತೀರ್ಮಾನ",
        "check_title": "ನಿಮ್ಮ ನಿರ್ಧಾರ ಪರಿಶೀಲನಾ ಪಟ್ಟಿ",
        "check_body": "ಖರೀದಿ ಅಥವಾ ಮಾರಾಟದ ಯಾವುದೇ ನಿರ್ಧಾರದ ಮೊದಲು: 1. ಕಂಪನಿಯ ಸ್ವಂತ ವರದಿಗಳನ್ನು ಓದಿ. 2. ಅದರ ಲಾಭ, ಸಾಲ ಮತ್ತು ಯೋಜನೆಗಳನ್ನು ನೋಡಿ. 3. ನೀವು ಎಷ್ಟು ನಷ್ಟ ಭರಿಸಬಲ್ಲಿರಿ ಎಂದು ಯೋಚಿಸಿ. 4. ಅರ್ಹ ಹಣಕಾಸು ಸಲಹೆಗಾರರೊಂದಿಗೆ ಮಾತನಾಡಿ.",
        "disclaimer": "ಇದು ಹಣಕಾಸು ಸಲಹೆ ಅಲ್ಲ. ಯಾವುದೇ ಷೇರನ್ನು ಖರೀದಿಸಲು, ಮಾರಲು ಅಥವಾ ಇಟ್ಟುಕೊಳ್ಳಲು ಈ ಆ್ಯಪ್ ಹೇಳುವುದಿಲ್ಲ.",
        "sp_welcome": "ನಮಸ್ಕಾರ, ಸ್ವಾಗತ. ನಾನು ನಿಮ್ಮ ಮಾರ್ಗದರ್ಶಿ. ಒಂದು ಸರಳ ಪ್ರಶ್ನೆಯನ್ನು ಒಟ್ಟಿಗೆ ನೋಡೋಣ. {name} ಕುರಿತ ಸುದ್ದಿಯ ಮನೋಭಾವ ಅದರ ಷೇರು ಬೆಲೆಯ ಚಲನೆಗೆ ಹೊಂದುತ್ತದೆಯೇ? ನಮ್ಮಲ್ಲಿ {days} ವಹಿವಾಟು ದಿನಗಳ ಡೇಟಾ ಇದೆ. ಇತ್ತೀಚಿನ ಮುಕ್ತಾಯ ಬೆಲೆ {price} ಡಾಲರ್.",
        "sp_vader": "ಮೊದಲು VADER ಅನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳೋಣ. ಇದನ್ನು ಪದ ಎಣಿಸುವ ಸಾಧನ ಎಂದು ಭಾವಿಸಿ. ಇದರಲ್ಲಿ ಪದಗಳ ಪಟ್ಟಿ ಇದೆ, ಮತ್ತು ಪ್ರತಿ ಪದಕ್ಕೂ ಒಂದು ಮನೋಭಾವ ಅಂಕವಿದೆ. ಲಾಭ ಮತ್ತು ದಾಖಲೆ ಧನಾತ್ಮಕ. ನಷ್ಟ ಮತ್ತು ಮೊಕದ್ದಮೆ ಋಣಾತ್ಮಕ. ಇದು ವೇಗ ಮತ್ತು ಉಚಿತ, ಆದರೆ ಕಥೆಯ ಅರ್ಥ ಇದಕ್ಕೆ ತಿಳಿಯುವುದಿಲ್ಲ.",
        "sp_ai": "ಈಗ AI. ಇದು ಅಪಾರ ಪಠ್ಯದ ಮೇಲೆ ತರಬೇತಿ ಪಡೆದ ದೊಡ್ಡ ಭಾಷಾ ಮಾದರಿ. ಪ್ರತಿ ಶೀರ್ಷಿಕೆಯನ್ನು ಮಾನವ ವಿಶ್ಲೇಷಕನಂತೆ ಓದಿ, ಷೇರು ಬೆಲೆಯ ಮೇಲೆ ಅದರ ಪರಿಣಾಮ ಏನಿರಬಹುದು ಎಂದು ಕೇಳುತ್ತದೆ. ಇದು ಸಂದರ್ಭವನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತದೆ, ಆದರೆ ನಿಧಾನ, ಆದ್ದರಿಂದ ಇತ್ತೀಚಿನ {n} ಲೇಖನಗಳನ್ನು ಓದುತ್ತದೆ.",
        "sp_example": "ಒಂದು ಉದಾಹರಣೆ ನೋಡೋಣ. ಶೀರ್ಷಿಕೆ ಹೇಳುತ್ತದೆ: Asia stocks rise as tech gains ahead of Apple results. VADER ಇದಕ್ಕೆ ಪ್ಲಸ್ 0.88 ನೀಡುತ್ತದೆ, ತುಂಬಾ ಧನಾತ್ಮಕ, ಏಕೆಂದರೆ ಅದು rise ಮತ್ತು gains ನೋಡುತ್ತದೆ. AI ಇದಕ್ಕೆ ಮೈನಸ್ 0.20 ನೀಡುತ್ತದೆ, ಸ್ವಲ್ಪ ಋಣಾತ್ಮಕ, ಏಕೆಂದರೆ ಫಲಿತಾಂಶಗಳಿಗೂ ಮುಂಚಿನ ಏರಿಕೆ ಅನಿಶ್ಚಿತತೆ ಆಗಿರಬಹುದು. VADER ಪದಗಳನ್ನು ಓದುತ್ತದೆ. AI ಅರ್ಥವನ್ನು ಓದುತ್ತದೆ.",
        "sp_same": "ಈಗ {name} ಗೆ ಅದೇ ದಿನದ ಸಂಖ್ಯೆಗಳು. VADER ಸಹಸಂಬಂಧ {vn}. {vt} AI ಸಹಸಂಬಂಧ {an}. {at}",
        "sp_next": "ಈಗ ಮರುದಿನದ ಸಂಖ್ಯೆಗಳು. VADER ಸಹಸಂಬಂಧ {vn}. {vt} AI ಸಹಸಂಬಂಧ {an}. {at}",
        "sp_charts": "ಮೇಲಿನ ಚಾರ್ಟ್ ಸುದ್ದಿಯ ಮನೋಭಾವವನ್ನು ತೋರಿಸುತ್ತದೆ. ನೇರಳೆ ರೇಖೆ VADER. ಕಿತ್ತಳೆ ಚುಕ್ಕೆಗಳು AI. ಕೆಂಪು ಎಂದರೆ ಋಣಾತ್ಮಕ. ಕೆಳಗಿನ ಚಾರ್ಟ್ ಹಸಿರು ರೇಖೆಯಲ್ಲಿ ಷೇರು ಬೆಲೆಯನ್ನು ತೋರಿಸುತ್ತದೆ, ಬೆಲೆ ಇಳಿದ ದಿನಗಳಲ್ಲಿ ಕೆಂಪು ಚುಕ್ಕೆಗಳಿವೆ.",
        "sp_headlines": "ಚಾರ್ಟ್‌ಗಳ ಕೆಳಗೆ ಇತ್ತೀಚಿನ ಶೀರ್ಷಿಕೆಗಳ ಕೋಷ್ಟಕ ಇದೆ. ಪ್ರತಿ ಸುದ್ದಿಗೂ AI ಮನೋಭಾವ ಮತ್ತು ಅದರ ಕಾರಣ ಇದೆ.",
        "sp_verdict": "ಈಗ {name} ಗೆ ಅಂತಿಮ ತೀರ್ಮಾನ. VADER ಪ್ರಕಾರ {vs}. AI ಪ್ರಕಾರ {as_}. {ag} ಮರುದಿನವನ್ನು ಊಹಿಸುತ್ತದೆ ಎಂಬುದಕ್ಕೆ ಸಾಕ್ಷಿ {ev} ಪ್ರತಿಶತ. {evt} ಈ ಆ್ಯಪ್ ಲಾಭ, ಸಾಲ, ಯೋಜನೆಗಳನ್ನು ನೋಡಲಾರದು. ಯಾವುದೇ ನಿರ್ಧಾರದ ಮೊದಲು ಅರ್ಹ ಹಣಕಾಸು ಸಲಹೆಗಾರರೊಂದಿಗೆ ಮಾತನಾಡಿ.",
        "sp_note": "ನೆನಪಿಡಿ, ಇದು ವಿದ್ಯಾರ್ಥಿ ಪ್ರಾಜೆಕ್ಟ್. ಇದು ಸಣ್ಣ ಮಾದರಿಯಲ್ಲಿ ಮಾದರಿಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. ಸುದ್ದಿ ಬೆಲೆಗಳನ್ನು ಚಲಿಸುತ್ತದೆ ಎಂದು ಇದು ಸಾಬೀತುಪಡಿಸುವುದಿಲ್ಲ, ಮತ್ತು ಇದು ಹಣಕಾಸು ಸಲಹೆ ಅಲ್ಲ.",
        "w_agree": "ಎರಡೂ ವಿಧಾನಗಳು ಸುಮಾರು {a} ಪ್ರತಿಶತ ಲೇಖನಗಳ ಮೇಲೆ ಒಪ್ಪುತ್ತವೆ.",
        "w_no_agree": "ಎರಡು ವಿಧಾನಗಳನ್ನು ಹೋಲಿಸಲು ಸಾಕಷ್ಟು AI ಡೇಟಾ ಇಲ್ಲ.",
        "w_split": "{p} ಪ್ರತಿಶತ ಧನಾತ್ಮಕ, {n} ಪ್ರತಿಶತ ತಟಸ್ಥ, ಮತ್ತು {g} ಪ್ರತಿಶತ ಋಣಾತ್ಮಕ.",
        "w_no_data": "ಇನ್ನೂ ಡೇಟಾ ಇಲ್ಲ",
        "w_plus": "ಪ್ಲಸ್",
        "w_minus": "ಮೈನಸ್",
    },
}

VADER_COLOR = "#7c3aed"
LLM_COLOR = "#f97316"
PRICE_COLOR = "#16a34a"
NEGATIVE_COLOR = "#dc2626"

st.set_page_config(page_title="Financial News Sentiment Analyzer", page_icon="📈", layout="wide")

st.markdown("""
<style>
.card {background:#ffffff; border-radius:14px; padding:18px 20px; margin-bottom:14px;
       box-shadow:0 2px 10px rgba(0,0,0,0.08); border-left:6px solid #7c3aed;}
.card.orange {border-left-color:#f97316;}
.card.green {border-left-color:#16a34a;}
.card.blue {border-left-color:#2563eb;}
.card.red {border-left-color:#dc2626;}
.big {font-size:28px; font-weight:700; margin:4px 0;}
.muted {color:#6b7280; font-size:14px;}
.hero {background:linear-gradient(135deg,#4f46e5,#06b6d4); color:white; border-radius:16px;
       padding:26px 30px; margin-bottom:20px;}
.hero h1 {color:white; margin:0 0 8px 0; font-size:34px;}
.hero p {margin:0; font-size:17px;}
</style>
""", unsafe_allow_html=True)


def tr(lang, key, **kw):
    """Get the text for a key in the chosen language, falling back to English."""
    text = STRINGS.get(lang, {}).get(key) or STRINGS["en"][key]
    return text.format(**kw) if kw else text


def card(title, body, accent=""):
    st.markdown(
        f'<div class="card {accent}"><div style="font-weight:700;font-size:18px">{title}</div>'
        f'<div style="margin-top:8px;color:#374151;font-size:15px;line-height:1.5">{body}</div></div>',
        unsafe_allow_html=True,
    )


def stat_card(label, value, note, accent=""):
    st.markdown(
        f'<div class="card {accent}"><div class="muted">{label}</div>'
        f'<div class="big">{value}</div><div class="muted">{note}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_llm(ticker: str):
    path = os.path.join(CACHE_DIR, f"llm_scored_{ticker}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["datetime"], unit="s").dt.normalize().astype("datetime64[ns]")
    return df


@st.cache_data(show_spinner="Gathering the latest news and prices. The first load takes about 30 seconds...")
def load_daily(ticker: str):
    llm = load_llm(ticker)
    if llm is None:
        return None, None

    prices = fetch_prices_long(ticker)
    raw = fetch_news_long(ticker)
    if raw.empty:
        return "no_news", None

    full = score(raw)
    vader_daily = align_to_trading_days(full, prices).rename(columns={"sentiment": "vader"})
    llm_daily = (
        align_to_trading_days(llm.assign(sentiment=llm["llm_score"]).dropna(subset=["llm_score"]), prices)
        .rename(columns={"sentiment": "llm"})
    )
    merged = vader_daily.merge(llm_daily[["date", "llm"]], on="date", how="left")
    merged = merged.merge(prices, on="date", how="inner")
    return merged, prices


def correlations(merged: pd.DataFrame) -> dict:
    out = {}
    for col in ("vader", "llm"):
        sub = merged.dropna(subset=[col, "return_pct"])
        out[f"{col}_same_day"] = round(sub[col].corr(sub["return_pct"]), 2) if len(sub) > 2 else None
        sub = merged.dropna(subset=[col, "next_return_pct"])
        out[f"{col}_next_day"] = round(sub[col].corr(sub["next_return_pct"]), 2) if len(sub) > 2 else None
    return out


def mood(value):
    if pd.isna(value):
        return "No score"
    if value > 0.05:
        return "😊 Positive"
    if value < -0.05:
        return "😟 Negative"
    return "😐 Neutral"


def label_of(s):
    if pd.isna(s):
        return None
    return "pos" if s > 0.05 else "neg" if s < -0.05 else "neu"


def fmt_corr(r):
    return "n/a" if r is None else f"{r:+.2f}"


def speak_num(lang, r):
    """Turn a correlation into spoken words, e.g. 'plus 0.23'."""
    if r is None:
        return tr(lang, "w_no_data")
    return f"{tr(lang, 'w_plus') if r >= 0 else tr(lang, 'w_minus')} {abs(r):.2f}"


def plain_meaning(lang, r):
    if r is None:
        return tr(lang, "w_no_data")
    if abs(r) < 0.1:
        return tr(lang, "p_none")
    strength = "p_weak" if abs(r) < 0.3 else "p_mod" if abs(r) < 0.5 else "p_strong"
    direction = "p_up" if r > 0 else "p_down"
    return f"{tr(lang, strength)} {tr(lang, direction)}"


def split_pct(series):
    """Return (positive %, negative %, neutral %) for mood scores, or None if empty."""
    s = series.dropna()
    if s.empty:
        return None
    pos = round((s > 0.05).mean() * 100)
    neg = round((s < -0.05).mean() * 100)
    neu = max(0, 100 - pos - neg)
    return pos, neg, neu


def split_text(lang, split):
    if split is None:
        return tr(lang, "w_no_data")
    pos, neg, neu = split
    return tr(lang, "w_split", p=pos, n=neu, g=neg)


def agree_text(lang, agreement):
    if agreement is None:
        return tr(lang, "w_no_agree")
    return tr(lang, "w_agree", a=agreement)


def build_verdict(merged, llm_table, stats):
    """All the numbers behind the final verdict. Nothing here is a prediction."""
    vader_split = split_pct(merged["vader"])
    ai_split = split_pct(llm_table["llm_score"]) if llm_table is not None else None

    agreement = None
    if llm_table is not None:
        both = llm_table.dropna(subset=["sentiment", "llm_score"])
        if len(both):
            same = both["sentiment"].apply(label_of) == both["llm_score"].apply(label_of)
            agreement = round(same.mean() * 100)

    next_day_values = [x for x in (stats["vader_next_day"], stats["llm_next_day"]) if x is not None]
    best_next = max(next_day_values) if next_day_values else None
    evidence = 0 if best_next is None or best_next <= 0 else round(min(best_next, 1) * 100)

    return {"vader": vader_split, "ai": ai_split, "agreement": agreement, "evidence": evidence}


def verdict_level(lang, evidence):
    if evidence < 30:
        return "red", tr(lang, "ev_low")
    if evidence < 60:
        return "orange", tr(lang, "ev_mid")
    return "green", tr(lang, "ev_high")


def mood_bars(lang, title, split):
    if split is None:
        st.info(f"{title}: {tr(lang, 'w_no_data')}")
        return
    pos, neg, neu = split
    st.markdown(f"**{title}**")
    st.caption(f"{tr(lang, 'pos')}: {pos}%")
    st.progress(pos)
    st.caption(f"{tr(lang, 'neu')}: {neu}%")
    st.progress(neu)
    st.caption(f"{tr(lang, 'neg')}: {neg}%")
    st.progress(neg)


def sentiment_chart(merged: pd.DataFrame, ticker: str):
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray", strokeDash=[4, 4]).encode(y="y:Q")
    vader_line = (
        alt.Chart(merged.dropna(subset=["vader"]))
        .mark_line(color=VADER_COLOR, strokeWidth=2.5)
        .encode(x=alt.X("date:T", title="Date"), y=alt.Y("vader:Q", title="Mood score (-1 to +1)"),
                tooltip=["date:T", alt.Tooltip("vader:Q", format="+.2f", title="VADER mood")])
    )
    llm_points = (
        alt.Chart(merged.dropna(subset=["llm"]))
        .mark_point(color=LLM_COLOR, filled=True, size=110)
        .encode(x="date:T", y="llm:Q",
                tooltip=["date:T", alt.Tooltip("llm:Q", format="+.2f", title="AI mood")])
    )
    neg_points = (
        alt.Chart(merged[merged["vader"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=60)
        .encode(x="date:T", y="vader:Q")
    )
    neg_llm = (
        alt.Chart(merged[merged["llm"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=110)
        .encode(x="date:T", y="llm:Q")
    )
    return alt.layer(zero_line, vader_line, llm_points, neg_points, neg_llm).properties(
        height=300, title=f"{ticker}: daily news mood (higher = more positive news)"
    )


def price_chart(merged: pd.DataFrame, ticker: str):
    price_line = (
        alt.Chart(merged)
        .mark_line(color=PRICE_COLOR, strokeWidth=2.5)
        .encode(x=alt.X("date:T", title="Date"),
                y=alt.Y("close:Q", title="Closing price (USD)", scale=alt.Scale(zero=False)),
                tooltip=["date:T", alt.Tooltip("close:Q", format="$.2f", title="Close")])
    )
    loss_points = (
        alt.Chart(merged[merged["return_pct"] < 0])
        .mark_point(color=NEGATIVE_COLOR, filled=True, size=70)
        .encode(x="date:T", y="close:Q",
                tooltip=["date:T", alt.Tooltip("close:Q", format="$.2f", title="Close"),
                         alt.Tooltip("return_pct:Q", format="+.2f", title="Change %")])
    )
    return alt.layer(price_line, loss_points).properties(
        height=260, title=f"{ticker}: closing share price (red dots = the stock fell that day)"
    )


def build_script(lang, name, days, latest_price, stats, ai_count, verdict):
    """The sentences the voice guide speaks, one section at a time, in the chosen language."""
    texts = [
        tr(lang, "sp_welcome", name=name, days=days, price=f"{latest_price:.2f}"),
        tr(lang, "sp_vader"),
        tr(lang, "sp_ai", n=ai_count),
        tr(lang, "sp_example"),
        tr(lang, "sp_same", name=name,
           vn=speak_num(lang, stats["vader_same_day"]), vt=plain_meaning(lang, stats["vader_same_day"]),
           an=speak_num(lang, stats["llm_same_day"]), at=plain_meaning(lang, stats["llm_same_day"])),
        tr(lang, "sp_next",
           vn=speak_num(lang, stats["vader_next_day"]), vt=plain_meaning(lang, stats["vader_next_day"]),
           an=speak_num(lang, stats["llm_next_day"]), at=plain_meaning(lang, stats["llm_next_day"])),
        tr(lang, "sp_charts"),
        tr(lang, "sp_headlines"),
        tr(lang, "sp_verdict", name=name,
           vs=split_text(lang, verdict["vader"]), as_=split_text(lang, verdict["ai"]),
           ag=agree_text(lang, verdict["agreement"]), ev=verdict["evidence"],
           evt=verdict_level(lang, verdict["evidence"])[1]),
        tr(lang, "sp_note"),
    ]
    return [{"text": t} for t in texts]


VOICE_TEMPLATE = """
<style>
  .vbtn {background:#7c3aed; color:white; border:none; border-radius:8px; padding:8px 14px;
         font-size:14px; cursor:pointer; margin:3px;}
  .vbtn.alt {background:#ffffff; color:#4c1d95; border:1px solid #7c3aed;}
  .vbtn:hover {opacity:0.85;}
</style>
<div style="font-family:Arial,sans-serif; background:#f5f3ff; border-radius:14px; padding:16px; border:1px solid #ddd6fe;">
  <div>
    <button class="vbtn" id="play"></button>
    <button class="vbtn alt" id="pause"></button>
    <button class="vbtn alt" id="resume"></button>
    <button class="vbtn alt" id="stop"></button>
  </div>
  <div id="jumplabel" style="margin-top:8px; font-size:13px; color:#6b7280;"></div>
  <div id="chips" style="margin-bottom:8px;"></div>
  <div id="status" style="color:#374151; font-size:14px; margin-bottom:6px;"></div>
  <div id="text" style="background:white; border-radius:10px; padding:12px; color:#111827;
       font-size:16px; line-height:1.6; min-height:40px;"></div>
</div>
<script>
const sections = __SECTIONS__;
const voicePrefs = __VOICES__;
const ui = __UI__;
const synth = window.speechSynthesis;
let runId = 0;
const statusEl = document.getElementById("status");
const textEl = document.getElementById("text");

document.getElementById("play").textContent = ui.play;
document.getElementById("pause").textContent = ui.pause;
document.getElementById("resume").textContent = ui.resume;
document.getElementById("stop").textContent = ui.stop;
document.getElementById("jumplabel").textContent = ui.jump;
statusEl.textContent = ui.press;

function setStatus(msg) { statusEl.textContent = msg; }

function pickVoice() {
  const all = synth.getVoices();
  for (const tag of voicePrefs) {
    const t = tag.toLowerCase();
    const matches = all.filter(v => v.lang && v.lang.toLowerCase().replace("_", "-").indexOf(t) === 0);
    if (matches.length) {
      return matches.find(v => /Natural|Google|Microsoft/i.test(v.name)) || matches[0];
    }
  }
  return null;
}

function splitSentences(text) {
  return text.split(/(?<=[.!?।॥])\\s+/);
}

function speakSection(i, myRun) {
  if (myRun !== runId) return;
  if (i >= sections.length) { setStatus(ui.done); return; }
  textEl.textContent = sections[i].text;
  const voice = pickVoice();
  if (!voice) { setStatus(ui.no_voice); return; }
  setStatus(ui.speaking.replace("{t}", ui.part + " " + (i + 1)).replace("{i}", i + 1).replace("{n}", sections.length));
  const parts = splitSentences(sections[i].text);
  parts.forEach((p, k) => {
    const u = new SpeechSynthesisUtterance(p);
    u.voice = voice;
    u.lang = voice.lang;
    u.rate = 0.9;
    u.pitch = 1.05;
    if (k === parts.length - 1) {
      u.onend = () => speakSection(i + 1, myRun);
    }
    synth.speak(u);
  });
}

function speakFrom(start, tries) {
  tries = tries || 0;
  if (synth.getVoices().length === 0 && tries < 10) {
    setTimeout(() => speakFrom(start, tries + 1), 300);
    return;
  }
  synth.cancel();
  runId++;
  speakSection(start, runId);
}

document.getElementById("play").onclick = () => speakFrom(0);
document.getElementById("pause").onclick = () => { synth.pause(); setStatus(ui.paused); };
document.getElementById("resume").onclick = () => { synth.resume(); setStatus(ui.resumed); };
document.getElementById("stop").onclick = () => {
  runId++;
  synth.cancel();
  textEl.textContent = "";
  setStatus(ui.stopped);
};

const chips = document.getElementById("chips");
sections.forEach((s, i) => {
  const b = document.createElement("button");
  b.className = "vbtn alt";
  b.textContent = ui.part + " " + (i + 1);
  b.onclick = () => speakFrom(i);
  chips.appendChild(b);
});
</script>
"""


def voice_player(lang, sections, voices):
    ui = {
        "play": tr(lang, "btn_play"), "pause": tr(lang, "btn_pause"),
        "resume": tr(lang, "btn_resume"), "stop": tr(lang, "btn_stop"),
        "jump": tr(lang, "jump"), "press": tr(lang, "press_play"),
        "speaking": tr(lang, "st_speaking"), "done": tr(lang, "st_done"),
        "paused": tr(lang, "st_paused"), "resumed": tr(lang, "st_resumed"),
        "stopped": tr(lang, "st_stopped"), "no_voice": tr(lang, "no_voice"),
        "part": tr(lang, "part"),
    }
    html = (VOICE_TEMPLATE
            .replace("__SECTIONS__", json.dumps(sections))
            .replace("__VOICES__", json.dumps(voices))
            .replace("__UI__", json.dumps(ui, ensure_ascii=False)))
    components.html(html, height=520)


# ---------- Sidebar ----------
lang_name = st.sidebar.selectbox(STRINGS["en"]["sb_language"], list(LANGUAGES.keys()))
lang = LANGUAGES[lang_name]["code"]
voices = LANGUAGES[lang_name]["voices"]

ticker = st.sidebar.selectbox(
    tr(lang, "sb_company"), TICKERS, format_func=lambda t: f"{t} · {COMPANY_NAMES.get(t, t)}"
)
st.sidebar.markdown(f"### {tr(lang, 'sb_how_title')}")
st.sidebar.markdown(tr(lang, "sb_how"))

# ---------- Header ----------
st.markdown(
    f'<div class="hero"><h1>📈 {tr(lang, "app_title")}</h1><p>{tr(lang, "hero")}</p></div>',
    unsafe_allow_html=True,
)

merged, prices = load_daily(ticker)

if merged is None:
    st.warning(f"No AI-scored news is saved for {ticker} yet. Check that the llm_cache folder is in the project.")
    st.stop()

if isinstance(merged, str) and merged == "no_news":
    st.error(
        "No news came back from Finnhub for this company just now. Check that the FINNHUB_API_KEY is correct "
        "in the app's Secrets, or wait a few minutes if the free limit was reached, then use Reboot app."
    )
    st.stop()

if merged.empty:
    st.warning(f"No matching trading days were found for {ticker}.")
    st.stop()

name = COMPANY_NAMES.get(ticker, ticker)
stats = correlations(merged)
latest_price = merged.sort_values("date")["close"].iloc[-1]
days = len(merged)
llm_table = load_llm(ticker)
ai_count = len(llm_table) if llm_table is not None else 0
verdict = build_verdict(merged, llm_table, stats)

# ---------- Voice guide ----------
st.subheader(tr(lang, "voice_title"))
st.caption(tr(lang, "voice_caption"))
voice_player(lang, build_script(lang, name, days, latest_price, stats, ai_count, verdict), voices)

# ---------- 1. Big picture ----------
st.subheader(tr(lang, "s_big"))
c1, c2, c3 = st.columns(3)
with c1:
    stat_card(tr(lang, "lbl_company"), ticker, name, "blue")
with c2:
    stat_card(tr(lang, "lbl_days"), str(days), tr(lang, "note_days"))
with c3:
    stat_card(tr(lang, "lbl_price"), f"${latest_price:,.2f}", tr(lang, "note_price"), "green")

# ---------- 2. Does news match prices? ----------
st.subheader(tr(lang, "s_match"))
card(tr(lang, "match_title"), tr(lang, "match_body"), "blue")

r1, r2 = st.columns(2)
with r1:
    stat_card(f"VADER · {tr(lang, 'same_day')}", fmt_corr(stats["vader_same_day"]),
              f"{tr(lang, 'q_same')} {plain_meaning(lang, stats['vader_same_day'])}")
with r2:
    stat_card(f"AI · {tr(lang, 'same_day')}", fmt_corr(stats["llm_same_day"]),
              f"{tr(lang, 'q_same')} {plain_meaning(lang, stats['llm_same_day'])}", "orange")
r3, r4 = st.columns(2)
with r3:
    stat_card(f"VADER · {tr(lang, 'next_day')}", fmt_corr(stats["vader_next_day"]),
              f"{tr(lang, 'q_next')} {plain_meaning(lang, stats['vader_next_day'])}")
with r4:
    stat_card(f"AI · {tr(lang, 'next_day')}", fmt_corr(stats["llm_next_day"]),
              f"{tr(lang, 'q_next')} {plain_meaning(lang, stats['llm_next_day'])}", "orange")

# ---------- 3. VADER vs AI ----------
st.subheader(tr(lang, "s_vs"))
card(tr(lang, "simple_title"), tr(lang, "simple_body"), "blue")

v1, v2 = st.columns(2)
with v1:
    card(tr(lang, "vader_title"), tr(lang, "vader_body"), "")
with v2:
    card(tr(lang, "ai_title"), tr(lang, "ai_body"), "orange")

card(tr(lang, "ex_title"), tr(lang, "ex_body"), "red")

# ---------- 4. Charts ----------
st.subheader(tr(lang, "s_charts"))
st.altair_chart(sentiment_chart(merged, ticker), width="stretch")
st.altair_chart(price_chart(merged, ticker), width="stretch")

# ---------- 5. Headlines ----------
st.subheader(tr(lang, "s_headlines"))
if llm_table is None:
    st.info(f"No AI-scored headlines are saved for {ticker}.")
else:
    view = llm_table.sort_values("datetime", ascending=False).head(50).copy()
    view["Date"] = view["date"].dt.strftime("%d %b %Y")
    view["AI mood"] = view["llm_score"].apply(mood)
    view["VADER score"] = view["sentiment"].round(2)
    view["AI score"] = view["llm_score"].round(2)
    view = view.rename(columns={"headline": "Headline", "llm_reason": "Why the AI thinks so"})
    st.dataframe(
        view[["Date", "Headline", "AI mood", "VADER score", "AI score", "Why the AI thinks so"]],
        width="stretch",
        hide_index=True,
    )

# ---------- 6. Final verdict ----------
st.subheader(tr(lang, "s_verdict"))
card(tr(lang, "cannot_title"), tr(lang, "cannot_body"), "blue")

st.markdown(f"#### {tr(lang, 'split_title')}")
b1, b2 = st.columns(2)
with b1:
    mood_bars(lang, tr(lang, "vader_bars"), verdict["vader"])
with b2:
    mood_bars(lang, tr(lang, "ai_bars"), verdict["ai"])

st.markdown(f"#### {tr(lang, 'agree_title')}")
stat_card(
    tr(lang, "agree_title"),
    "n/a" if verdict["agreement"] is None else f"{verdict['agreement']}%",
    tr(lang, "agree_help"),
    "orange",
)

st.markdown(f"#### {tr(lang, 'ev_title')}")
level, ev_text = verdict_level(lang, verdict["evidence"])
st.progress(verdict["evidence"])
st.caption(tr(lang, "ev_caption", v=verdict["evidence"]))
card(f"{tr(lang, 'verdict_label')}: {ev_text}", tr(lang, "ev_note"), level)

card(tr(lang, "check_title"), tr(lang, "check_body"), "green")

st.warning(tr(lang, "disclaimer"))
