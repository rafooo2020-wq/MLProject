"""
Phishing Website Detector / كاشف مواقع التصيّد  (CS 435 Machine Learning project)

Team: Ghaida Almukhlifi (432205252), Rafa Alsuhaibani (441203170)

A bilingual (English / Arabic) Streamlit web app. The user sets the 30 website
indicators, the app sends them to the trained Random Forest model and shows
the predicted probability of phishing.

Run with:  python -m streamlit run app.py
"""

import html
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "phishing_rf_model.joblib"   # saved from the notebook (optional)
TRAIN_PATH = BASE_DIR / "train.csv"                  # created in Part 10 of the notebook
TEST_PATH = BASE_DIR / "test.csv"

# ---------------------------------------------------------------------------
# Interface texts (English / Arabic)
# ---------------------------------------------------------------------------
UI = {
    "en": {
        "brand": "Phishing Detector",
        "title": "Is this website a phishing attempt?",
        "subtitle": "Enter a website's indicators and a Random Forest model estimates how likely it is to be phishing.",
        "stat_acc": "test accuracy",
        "stat_models": "models compared",
        "stat_ind": "website indicators",
        "tab_predict": "Check a website",
        "tab_about": "About the model",
        "intro": "Set each indicator. In the dataset, -1 is a phishing-like sign, 0 is suspicious and 1 is a legitimate-like sign.",
        "btn_phish": "Try a phishing example",
        "btn_legit": "Try a legitimate example",
        "btn_reset": "Reset all",
        "key_title": "Key indicators",
        "key_sub": "These eight have the largest effect on the model's decisions.",
        "more": "More indicators ({n})",
        "prob_label": "Phishing probability",
        "verdict_phish": "Likely phishing",
        "verdict_legit": "Likely legitimate",
        "stat_risk": "Risk level",
        "lvl_low": "Low",
        "lvl_mid": "Medium",
        "lvl_high": "High",
        "stat_signs": "Phishing-like signs",
        "stat_threshold": "Decision threshold",
        "map_title": "Indicator map",
        "legend_phish": "Phishing-like",
        "legend_mid": "Suspicious",
        "legend_legit": "Legitimate-like",
        "truth_phishing": "phishing",
        "truth_legitimate": "legitimate",
        "example_info": "This example is a real {truth} website from the test set.",
        "disclaimer": "Educational demo. The model reads pre-extracted indicators, not raw URLs, and should not be your only security check.",
        "model_missing": "Model not found. Put train.csv (or phishing_rf_model.joblib) next to app.py.",
        "about_model_title": "The model",
        "about_model_text": "A Random Forest of 100 decision trees. It was the best of the four models compared in the project, evaluated on 1,145 test websites.",
        "about_how_title": "How it decides",
        "about_how_text": "Each of the 100 trees estimates whether the website is phishing, and the forest averages these estimates. A website is flagged when the average reaches 50%.",
        "limits_title": "Limitations",
        "limits": [
            "Test scores come from one held-out test set; cross-validation gave similar results.",
            "The dataset holds pre-extracted indicators from an older collection, so newer phishing techniques may be missing.",
            "The model cannot analyse a raw URL directly.",
        ],
        "results_title": "Model comparison",
        "results_sub": "Scores on the 1,145 websites held out for testing. The best score in each column is highlighted.",
        "col_model": "Model",
        "best": "Used here",
        "importance_title": "Most important indicators",
        "importance_sub": "Share of the Random Forest's decisions explained by each indicator.",
        "footer": "CS 435 Machine Learning project. Data: UCI Phishing Websites.",
        "metric_names": {
            "Accuracy": "Accuracy",
            "Precision": "Precision",
            "Recall": "Recall",
            "F1-score": "F1-score",
            "ROC-AUC": "ROC-AUC",
        },
        "model_names": {
            "Logistic Regression": "Logistic Regression",
            "Decision Tree": "Decision Tree",
            "Random Forest": "Random Forest",
            "SVM": "SVM",
        },
        "values": {-1: "Phishing-like (-1)", 0: "Suspicious (0)", 1: "Legitimate-like (1)"},
    },
    "ar": {
        "brand": "كاشف التصيّد",
        "title": "هل هذا الموقع محاولة تصيّد؟",
        "subtitle": "أدخل مؤشرات الموقع ليقدّر نموذج الغابة العشوائية احتمال كونه موقع تصيّد.",
        "stat_acc": "دقة الاختبار",
        "stat_models": "نماذج تمت مقارنتها",
        "stat_ind": "مؤشرًا للموقع",
        "tab_predict": "فحص موقع",
        "tab_about": "عن النموذج",
        "intro": "حدّد قيمة كل مؤشر. في البيانات: القيمة -1 علامة شبيهة بالتصيّد، و0 مشبوهة، و1 علامة شبيهة بالموقع السليم.",
        "btn_phish": "جرّب مثال تصيّد",
        "btn_legit": "جرّب مثالًا سليمًا",
        "btn_reset": "إعادة الضبط",
        "key_title": "المؤشرات الرئيسية",
        "key_sub": "هذه المؤشرات الثمانية هي الأكثر تأثيرًا في قرارات النموذج.",
        "more": "مؤشرات أخرى ({n})",
        "prob_label": "احتمال التصيّد",
        "verdict_phish": "تصيّد محتمل",
        "verdict_legit": "موقع سليم محتمل",
        "stat_risk": "مستوى الخطورة",
        "lvl_low": "منخفض",
        "lvl_mid": "متوسط",
        "lvl_high": "عالٍ",
        "stat_signs": "علامات شبيهة بالتصيّد",
        "stat_threshold": "حدّ القرار",
        "map_title": "خريطة المؤشرات",
        "legend_phish": "شبيه بالتصيّد",
        "legend_mid": "مشبوه",
        "legend_legit": "شبيه بالسليم",
        "truth_phishing": "تصيّد",
        "truth_legitimate": "سليم",
        "example_info": "هذا المثال موقع {truth} حقيقي من مجموعة الاختبار.",
        "disclaimer": "نموذج تعليمي. يقرأ النموذج مؤشرات جاهزة وليس الروابط الخام، ولا ينبغي أن يكون وسيلتك الوحيدة للتحقق من الأمان.",
        "model_missing": "لم يتم العثور على النموذج. ضع الملف train.csv (أو phishing_rf_model.joblib) بجانب app.py.",
        "about_model_title": "النموذج",
        "about_model_text": "غابة عشوائية من 100 شجرة قرار. كانت الأفضل بين النماذج الأربعة التي قارنّاها في المشروع، وتم تقييمها على 1,145 موقعًا في مجموعة الاختبار.",
        "about_how_title": "كيف يقرر النموذج",
        "about_how_text": "تقدّر كل شجرة من الأشجار المئة ما إذا كان الموقع تصيّدًا، ثم تأخذ الغابة متوسط هذه التقديرات. يُصنَّف الموقع كتصيّد عندما يبلغ المتوسط 50% أو أكثر.",
        "limits_title": "حدود النموذج",
        "limits": [
            "نتائج الاختبار مأخوذة من مجموعة اختبار واحدة، وقد أعطى التحقق المتقاطع نتائج مشابهة.",
            "البيانات مؤشرات جاهزة من مجموعة قديمة، لذلك قد لا تشمل أساليب التصيّد الأحدث.",
            "لا يستطيع النموذج تحليل الرابط الخام مباشرة.",
        ],
        "results_title": "مقارنة النماذج",
        "results_sub": "النتائج على 1,145 موقعًا محجوزة للاختبار. أفضل قيمة في كل عمود مظلَّلة.",
        "col_model": "النموذج",
        "best": "المستخدم هنا",
        "importance_title": "أهم المؤشرات",
        "importance_sub": "نسبة مساهمة كل مؤشر في قرارات الغابة العشوائية.",
        "footer": "مشروع تعلم الآلة <bdi>CS 435</bdi>. البيانات: <bdi>UCI Phishing Websites</bdi>.",
        "metric_names": {
            "Accuracy": "الدقة (Accuracy)",
            "Precision": "الضبط (Precision)",
            "Recall": "الاستدعاء (Recall)",
            "F1-score": "F1",
            "ROC-AUC": "ROC-AUC",
        },
        "model_names": {
            "Logistic Regression": "الانحدار اللوجستي",
            "Decision Tree": "شجرة القرار",
            "Random Forest": "الغابة العشوائية",
            "SVM": "آلة المتجهات الداعمة (SVM)",
        },
        # \u200e (left-to-right mark) keeps "(-1)" readable inside Arabic text
        "values": {
            -1: "شبيه بالتصيّد \u200e(-1)\u200e",
            0: "مشبوه \u200e(0)\u200e",
            1: "شبيه بالسليم \u200e(1)\u200e",
        },
    },
}

# ---------------------------------------------------------------------------
# Feature definitions: name -> allowed values
# Coding used by the dataset: -1 = phishing-like, 0 = suspicious, 1 = legitimate-like
# ---------------------------------------------------------------------------
TERNARY = [-1, 0, 1]
BINARY = [-1, 1]

FEATURE_VALUES = {
    "having_ip_address": BINARY,
    "url_length": TERNARY,
    "shortining_service": BINARY,
    "having_at_symbol": BINARY,
    "double_slash_redirecting": BINARY,
    "prefix_suffix": BINARY,
    "having_sub_domain": TERNARY,
    "sslfinal_state": TERNARY,
    "domain_registration_length": BINARY,
    "favicon": BINARY,
    "port": BINARY,
    "https_token": BINARY,
    "request_url": BINARY,
    "url_of_anchor": TERNARY,
    "links_in_tags": TERNARY,
    "sfh": TERNARY,
    "submitting_to_email": BINARY,
    "abnormal_url": BINARY,
    "redirect": [0, 1],            # this feature only takes the values 0 and 1
    "on_mouseover": BINARY,
    "rightclick": BINARY,
    "popupwindow": BINARY,
    "iframe": BINARY,
    "age_of_domain": BINARY,
    "dnsrecord": BINARY,
    "web_traffic": TERNARY,
    "page_rank": BINARY,
    "google_index": BINARY,
    "links_pointing_to_page": TERNARY,
    "statistical_report": BINARY,
}

# feature -> (English name, English description, Arabic name, Arabic description)
FEATURE_TEXT = {
    "having_ip_address": ("IP address in URL", "Does the URL use an IP address instead of a domain name?", "استخدام عنوان IP في الرابط", "هل يستخدم الرابط عنوان IP بدل اسم النطاق؟"),
    "url_length": ("URL length", "Length of the URL (very long URLs can hide the real domain).", "طول الرابط", "طول الرابط (الروابط الطويلة جدًا قد تخفي النطاق الحقيقي)."),
    "shortining_service": ("URL shortening service", "Is a URL shortening service used?", "خدمة اختصار الروابط", "هل تُستخدم خدمة لاختصار الروابط؟"),
    "having_at_symbol": ("'@' symbol in URL", "Does the URL contain an '@' symbol?", "وجود رمز @ في الرابط", "هل يحتوي الرابط على رمز '@'؟"),
    "double_slash_redirecting": ("Double-slash redirect", "Is there a '//' redirect inside the URL path?", "إعادة التوجيه بـ //", "هل توجد إعادة توجيه بـ '//' داخل مسار الرابط؟"),
    "prefix_suffix": ("Hyphen in domain", "Does the domain name contain a '-' (prefix/suffix)?", "شرطة (-) في النطاق", "هل يحتوي اسم النطاق على شرطة '-'؟"),
    "having_sub_domain": ("Number of sub-domains", "Number of sub-domains in the URL.", "عدد النطاقات الفرعية", "عدد النطاقات الفرعية في الرابط."),
    "sslfinal_state": ("SSL / HTTPS state", "HTTPS usage and trustworthiness of the SSL certificate.", "حالة شهادة SSL وHTTPS", "استخدام HTTPS وموثوقية شهادة SSL."),
    "domain_registration_length": ("Domain registration length", "How long the domain is registered for.", "مدة تسجيل النطاق", "المدة التي سُجّل بها النطاق."),
    "favicon": ("External favicon", "Is the favicon loaded from an external domain?", "أيقونة موقع من نطاق خارجي", "هل تُحمَّل أيقونة الموقع من نطاق خارجي؟"),
    "port": ("Non-standard port", "Is a non-standard port used?", "منفذ غير قياسي", "هل يُستخدم منفذ غير قياسي؟"),
    "https_token": ("'https' token in domain", "Does the domain part contain the word 'https' as a trick?", "كلمة https داخل النطاق", "هل يحتوي اسم النطاق على كلمة 'https' كخدعة؟"),
    "request_url": ("External page objects", "Share of page objects (images, etc.) loaded from other domains.", "عناصر الصفحة من نطاقات خارجية", "نسبة عناصر الصفحة (الصور وغيرها) المحمَّلة من نطاقات أخرى."),
    "url_of_anchor": ("External anchor links", "Share of anchor (<a>) links pointing to other domains.", "الروابط الخارجية في الصفحة", "نسبة روابط <a> التي تشير إلى نطاقات أخرى."),
    "links_in_tags": ("Links in meta/script tags", "Share of links in meta/script/link tags pointing to other domains.", "الروابط داخل وسوم meta وscript", "نسبة الروابط في وسوم meta وscript وlink التي تشير إلى نطاقات أخرى."),
    "sfh": ("Server form handler", "Server Form Handler: where submitted form data is sent.", "جهة معالجة النماذج (SFH)", "معالج النموذج في الخادم: أين تُرسل بيانات النموذج."),
    "submitting_to_email": ("Submit to email", "Does the page submit data directly to an email address?", "إرسال البيانات إلى بريد إلكتروني", "هل ترسل الصفحة البيانات مباشرة إلى بريد إلكتروني؟"),
    "abnormal_url": ("Abnormal URL (WHOIS)", "Does the host name match the registered identity (WHOIS)?", "رابط غير طبيعي (WHOIS)", "هل يطابق اسم المضيف الهوية المسجّلة (WHOIS)؟"),
    "redirect": ("Number of redirects", "Number of redirects (this feature only takes the values 0 and 1).", "عدد عمليات إعادة التوجيه", "عدد عمليات إعادة التوجيه (هذه الخاصية تأخذ القيمتين 0 و1 فقط)."),
    "on_mouseover": ("Mouse-over status bar change", "Does a mouse-over change the status bar text?", "تغيير شريط الحالة عند تمرير الماوس", "هل يغيّر تمرير الماوس نص شريط الحالة؟"),
    "rightclick": ("Right-click disabled", "Is right-click disabled on the page?", "تعطيل النقر الأيمن", "هل النقر الأيمن معطّل في الصفحة؟"),
    "popupwindow": ("Pop-up windows", "Does the page open pop-up windows with text fields?", "النوافذ المنبثقة", "هل تفتح الصفحة نوافذ منبثقة فيها حقول نصية؟"),
    "iframe": ("Hidden iframe", "Is an invisible iframe used?", "إطار iframe مخفي", "هل يُستخدم إطار iframe غير مرئي؟"),
    "age_of_domain": ("Domain age", "Age of the domain.", "عمر النطاق", "عمر النطاق."),
    "dnsrecord": ("DNS record", "Is there a DNS record for the domain?", "سجل DNS", "هل يوجد سجل DNS للنطاق؟"),
    "web_traffic": ("Website traffic", "Popularity of the website (traffic rank).", "حركة زيارات الموقع", "شعبية الموقع (ترتيب الزيارات)."),
    "page_rank": ("PageRank", "PageRank of the website.", "ترتيب الصفحة (PageRank)", "قيمة PageRank للموقع."),
    "google_index": ("Google indexing", "Is the page indexed by Google?", "الفهرسة في جوجل", "هل الصفحة مفهرسة في جوجل؟"),
    "links_pointing_to_page": ("Links pointing to page", "Number of other pages linking to this page.", "عدد الروابط المشيرة للصفحة", "عدد الصفحات الأخرى التي تشير إلى هذه الصفحة."),
    "statistical_report": ("Statistical reports", "Does the host appear in phishing statistical reports?", "التقارير الإحصائية", "هل يظهر المضيف في تقارير التصيّد الإحصائية؟"),
}

# Most influential features according to the SHAP analysis (Part 19.1)
TOP_FEATURES = [
    "sslfinal_state", "url_of_anchor", "having_sub_domain", "prefix_suffix",
    "links_in_tags", "web_traffic", "sfh", "request_url",
]
OTHER_FEATURES = [f for f in FEATURE_VALUES if f not in TOP_FEATURES]

# Test-set results from the project notebook (Part 18)
RESULTS = {
    "Logistic Regression": [0.9153, 0.9186, 0.9171, 0.9179, 0.9767],
    "Decision Tree": [0.9476, 0.9508, 0.9475, 0.9492, 0.9811],
    "Random Forest": [0.9624, 0.9757, 0.9509, 0.9632, 0.9940],
    "SVM": [0.9581, 0.9641, 0.9543, 0.9592, 0.9912],
}
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

# Colors used for indicator values and verdicts
COLOR_PHISH, COLOR_MID, COLOR_LEGIT = "#F0645B", "#E9B949", "#34C3A0"

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;500;600;700&display=swap');

:root {
    --ink: #0B1220; --teal: #0F766E; --text: #14202E;
    --muted: #5E7084; --line: #E1E8EF;
}

html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, [data-baseweb="select"] div,
[data-baseweb="popover"] li, button[data-baseweb="tab"] p {
    font-family: 'Readex Pro', 'Segoe UI', Tahoma, sans-serif;
}
__DIRECTION__

/* hide Streamlit's own chrome */
header, header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }

.stApp {
    color: var(--text);
    background:
        radial-gradient(900px 420px at 100% -5%, rgba(52, 195, 160, .13), transparent 70%),
        radial-gradient(800px 420px at -5% 0%, rgba(70, 110, 255, .07), transparent 70%),
        #F2F5F8;
}
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1200px; padding-top: 1.6rem; padding-bottom: 2.5rem;
}

/* top bar */
.nav-brand { display: flex; align-items: center; gap: .7rem; font-weight: 600; font-size: 1.08rem; color: var(--ink); padding: .3rem 0; }
.nav-logo {
    width: 36px; height: 36px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #0F766E, #34C3A0); box-shadow: 0 10px 22px -10px rgba(15, 118, 110, .8);
}
.st-key-lang_choice > div { display: flex; justify-content: flex-end; }

/* hero */
.hero {
    position: relative; overflow: hidden; border-radius: 24px; padding: 2.6rem 2.8rem 2.2rem; margin: .6rem 0 1.8rem;
    color: #EAF1F8;
    background:
        radial-gradient(520px 260px at 88% 0%, rgba(52, 195, 160, .30), transparent 65%),
        radial-gradient(480px 300px at 0% 100%, rgba(80, 120, 255, .22), transparent 65%),
        linear-gradient(135deg, #0A1322 0%, #10233E 100%);
    box-shadow: 0 34px 60px -34px rgba(10, 19, 34, .65);
}
.hero::before {
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background-image: radial-gradient(rgba(255, 255, 255, .08) 1px, transparent 1px); background-size: 22px 22px;
    -webkit-mask-image: radial-gradient(ellipse at 80% 20%, #000, transparent 70%);
    mask-image: radial-gradient(ellipse at 80% 20%, #000, transparent 70%);
}
.hero-shield { position: absolute; inset-inline-end: 2.6rem; top: 50%; transform: translateY(-50%); width: 190px; }
.hero-body { position: relative; max-width: 600px; }
.hero-title { font-size: 2.5rem; font-weight: 600; line-height: 1.2; margin: 0 0 .8rem; color: #fff; letter-spacing: __TRACK__; }
.hero-sub { color: #B7C6D8; font-size: 1.05rem; line-height: 1.75; margin: 0 0 1.7rem; }
.hero-stats { display: flex; gap: 2.4rem; }
.hero-stat b { display: block; font-size: 1.65rem; font-weight: 600; color: #fff; line-height: 1.1; }
.hero-stat span { color: #8FA3BA; font-size: .85rem; }

/* tabs */
button[data-baseweb="tab"] { padding: .7rem 1.2rem; }
button[data-baseweb="tab"] p { font-size: 1rem; font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--teal); font-weight: 600; }
[data-baseweb="tab-highlight"] { background: var(--teal) !important; height: 3px !important; }
[data-baseweb="tab-border"] { background: var(--line) !important; }

/* buttons */
.stButton button {
    border-radius: 12px; font-weight: 500; padding: .55rem 1.15rem; background: #fff; color: var(--text);
    border: 1px solid var(--line); box-shadow: 0 1px 2px rgba(15, 27, 45, .05); transition: all .15s ease;
}
.stButton button:hover { transform: translateY(-1px); box-shadow: 0 10px 20px -12px rgba(15, 27, 45, .4); }
.st-key-btn_phish button { color: #B4372F; border-color: rgba(240, 100, 91, .45); background: #FFF6F5; }
.st-key-btn_legit button { color: #0B6B63; border-color: rgba(15, 118, 110, .40); background: #F1FAF8; }
.st-key-btn_reset button { color: var(--muted); background: transparent; box-shadow: none; }

/* input card */
.st-key-inputs_card {
    background: #fff; border: 1px solid var(--line); border-radius: 24px; padding: 1.7rem 1.8rem 1.3rem;
    box-shadow: 0 22px 50px -30px rgba(15, 27, 45, .4);
}
.sec-title { font-size: 1.2rem; font-weight: 600; color: var(--ink); margin: 0; }
.sec-sub { color: var(--muted); font-size: .92rem; margin: .3rem 0 1.2rem; }
div[data-testid="stSelectbox"] label p { font-size: .88rem; font-weight: 500; color: #2A3A4C; }
div[data-baseweb="select"] > div {
    border-radius: 12px; background: #F6F9FB; border: 1px solid var(--line); min-height: 46px;
    transition: border-color .15s ease, box-shadow .15s ease;
}
div[data-baseweb="select"] > div:hover { border-color: #8CCFC4; }
div[data-baseweb="select"] > div:focus-within { border-color: var(--teal); box-shadow: 0 0 0 3px rgba(15, 118, 110, .15); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: #FBFCFD; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stAlert"] { border-radius: 14px; }

/* verdict panel */
.verdict {
    position: relative; border-radius: 24px; padding: 1.6rem 1.6rem 1.4rem; text-align: center; color: #E8EEF5;
    background:
        radial-gradient(360px 220px at 50% 0%, rgba(255, 255, 255, .08), transparent 70%),
        linear-gradient(180deg, #10203A, #0A1322);
    border: 1px solid rgba(255, 255, 255, .07);
}
.verdict-label { color: #93A4B8; font-size: .92rem; margin-bottom: .1rem; }
.gauge { width: 100%; max-width: 310px; display: block; margin: 0 auto; }
.verdict-pct { font-size: 3.2rem; font-weight: 600; line-height: 1; margin-top: -.15rem; direction: ltr; letter-spacing: -0.02em; }
.verdict-pill { display: inline-block; margin: .8rem 0 1.3rem; padding: .4rem 1.1rem; border-radius: 999px; font-weight: 600; font-size: 1.02rem; }
.verdict-stats { display: flex; border-top: 1px solid rgba(255, 255, 255, .09); border-bottom: 1px solid rgba(255, 255, 255, .09); margin-bottom: 1.2rem; }
.vstat { flex: 1; padding: .9rem .3rem; }
.vstat + .vstat { border-inline-start: 1px solid rgba(255, 255, 255, .09); }
.vstat b { display: block; font-size: 1.12rem; font-weight: 600; }
.vstat span { color: #8FA3BA; font-size: .78rem; }
.map-title { color: #93A4B8; font-size: .85rem; margin-bottom: .6rem; }
.map { display: grid; grid-template-columns: repeat(10, 1fr); gap: 6px; direction: ltr; }
.map i { display: block; aspect-ratio: 1; border-radius: 5px; }
.map-legend { display: flex; justify-content: center; flex-wrap: wrap; gap: .5rem 1rem; margin-top: .8rem; color: #8FA3BA; font-size: .76rem; }
.map-legend em { font-style: normal; display: inline-flex; align-items: center; gap: .35rem; }
.map-legend em::before { content: ""; width: 9px; height: 9px; border-radius: 3px; background: var(--c); }

/* about tab */
.info-card, .panel {
    background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 1.5rem 1.6rem;
    box-shadow: 0 22px 50px -32px rgba(15, 27, 45, .4);
}
.info-card { min-height: 235px; }
.panel { margin-top: 1.2rem; }
.info-icon { width: 42px; height: 42px; border-radius: 13px; display: flex; align-items: center; justify-content: center; margin-bottom: 1rem; background: rgba(15, 118, 110, .10); }
.info-card h3, .panel h3 { font-size: 1.1rem; font-weight: 600; margin: 0 0 .5rem; color: var(--ink); }
.info-card p, .info-card li, .panel p { color: var(--muted); font-size: .95rem; line-height: 1.8; margin: 0; }
.info-card ul { margin: 0; padding-inline-start: 1.1rem; }
.panel .sub { margin-bottom: 1rem; }
.table-wrap { overflow-x: auto; }
table.cmp { width: 100%; border-collapse: collapse; font-size: .95rem; }
table.cmp th { text-align: start; color: var(--muted); font-weight: 500; font-size: .85rem; padding: .65rem .9rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
table.cmp td { padding: .85rem .9rem; border-bottom: 1px solid #EEF2F6; font-variant-numeric: tabular-nums; }
table.cmp tr:last-child td { border-bottom: 0; }
table.cmp td.name { font-weight: 600; color: var(--ink); white-space: nowrap; }
table.cmp td.best { font-weight: 600; color: #0B6B63; background: rgba(15, 118, 110, .09); }
.badge { display: inline-block; margin-inline-start: .55rem; padding: .12rem .6rem; border-radius: 999px; background: var(--teal); color: #fff; font-size: .72rem; font-weight: 500; }
.bars .row { display: flex; align-items: center; gap: 1rem; margin: .65rem 0; }
.bars .name { flex: 0 0 36%; font-size: .93rem; color: var(--text); }
.bars .track { flex: 1; height: 10px; border-radius: 999px; background: #EDF2F6; overflow: hidden; }
.bars .fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0F766E, #34C3A0); }
.bars .val { flex: 0 0 3.4rem; text-align: end; font-size: .88rem; color: var(--muted); direction: ltr; }
.footer { text-align: center; color: #8696A8; font-size: .85rem; margin-top: 2.4rem; }
</style>
"""


def build_css(lang):
    direction = (
        "body { direction: rtl; }\n"
        ".stApp [data-testid='stMarkdownContainer'], .stApp label { text-align: right; }"
        if lang == "ar" else ""
    )
    return (CSS.replace("__DIRECTION__", direction)
               .replace("__TRACK__", "0" if lang == "ar" else "-0.02em"))


# ---------------------------------------------------------------------------
# Helpers that build text and HTML
# ---------------------------------------------------------------------------
def feature_name(feature, lang):
    en_name, _, ar_name, _ = FEATURE_TEXT[feature]
    return ar_name if lang == "ar" else en_name


def feature_help(feature, lang):
    _, en_desc, _, ar_desc = FEATURE_TEXT[feature]
    return f"{ar_desc if lang == 'ar' else en_desc}\n\n`{feature}`"


def value_label(value, feature, lang):
    if feature == "redirect":
        return str(value)
    return UI[lang]["values"][value]


def brand_html(t):
    return (
        '<div class="nav-brand"><div class="nav-logo">'
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6z"/>'
        '<path d="M8.5 12l2.5 2.5 4.5-5"/></svg></div>'
        f'<span>{t["brand"]}</span></div>'
    )


def hero_html(t):
    shield = (
        '<svg class="hero-shield" viewBox="0 0 200 230" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M100 10 L185 42 V112 C185 164 148 200 100 220 C52 200 15 164 15 112 V42 Z" '
        'stroke="rgba(120,230,205,.55)" stroke-width="2"/>'
        '<path d="M100 30 L168 55 V112 C168 154 138 184 100 201 C62 184 32 154 32 112 V55 Z" '
        'fill="rgba(52,195,160,.10)" stroke="rgba(120,230,205,.25)" stroke-width="1.5"/>'
        '<path d="M68 112 l24 24 l42 -50" stroke="#7BE6CB" stroke-width="8" stroke-linecap="round" '
        'stroke-linejoin="round"/></svg>'
    )
    stats = (
        f'<div class="hero-stat"><b>96.2%</b><span>{t["stat_acc"]}</span></div>'
        f'<div class="hero-stat"><b>4</b><span>{t["stat_models"]}</span></div>'
        f'<div class="hero-stat"><b>30</b><span>{t["stat_ind"]}</span></div>'
    )
    return (
        f'<div class="hero">{shield}<div class="hero-body">'
        f'<h1 class="hero-title">{t["title"]}</h1>'
        f'<p class="hero-sub">{t["subtitle"]}</p>'
        f'<div class="hero-stats">{stats}</div></div></div>'
    )


def gauge_svg(prob, color):
    """Semicircle gauge with colored zones, a progress arc, a needle and a mark at 50%."""
    r, cx, cy = 96, 120, 122
    arc = f"M{cx - r} {cy} A{r} {r} 0 0 1 {cx + r} {cy}"
    length = math.pi * r

    def zone(start, size, zone_color):
        return (
            f'<path d="{arc}" fill="none" stroke="{zone_color}" stroke-opacity="0.30" stroke-width="12" '
            f'stroke-dasharray="{size * length:.1f} {length:.1f}" stroke-dashoffset="{-start * length:.1f}"/>'
        )

    angle = math.pi * (1 - prob)                       # pi = left (0%), 0 = right (100%)
    nx, ny = cx + 74 * math.cos(angle), cy - 74 * math.sin(angle)
    progress = max(prob * length, 0.01)
    return (
        '<svg class="gauge" viewBox="0 0 240 150" xmlns="http://www.w3.org/2000/svg">'
        + zone(0, 0.30, COLOR_LEGIT) + zone(0.30, 0.40, COLOR_MID) + zone(0.70, 0.30, COLOR_PHISH)
        + f'<path d="{arc}" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round" '
          f'stroke-dasharray="{progress:.1f} {length:.1f}"/>'
        + f'<line x1="{cx}" y1="{cy - r - 11}" x2="{cx}" y2="{cy - r + 11}" stroke="#E8EEF5" stroke-width="2"/>'
        + f'<text x="{cx - r}" y="{cy + 18}" fill="#8FA3BA" font-size="10" text-anchor="middle">0%</text>'
        + f'<text x="{cx + r}" y="{cy + 18}" fill="#8FA3BA" font-size="10" text-anchor="middle">100%</text>'
        + f'<text x="{cx}" y="{cy - r - 16}" fill="#8FA3BA" font-size="10" text-anchor="middle">50%</text>'
        + f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#E8EEF5" stroke-width="3" stroke-linecap="round"/>'
        + f'<circle cx="{cx}" cy="{cy}" r="8" fill="#E8EEF5"/><circle cx="{cx}" cy="{cy}" r="3.5" fill="#0A1322"/>'
        + '</svg>'
    )


def verdict_html(prob, vals, lang):
    t = UI[lang]
    if prob < 0.30:
        color, level = COLOR_LEGIT, t["lvl_low"]
    elif prob < 0.70:
        color, level = COLOR_MID, t["lvl_mid"]
    else:
        color, level = COLOR_PHISH, t["lvl_high"]
    title = t["verdict_phish"] if prob >= 0.5 else t["verdict_legit"]
    n_signals = sum(1 for f in FEATURE_VALUES if vals[f] == -1)

    # Indicator map: one small square per indicator, colored by its current value
    value_colors = {-1: COLOR_PHISH, 0: COLOR_MID, 1: COLOR_LEGIT}
    cells = "".join(
        f'<i style="background:{value_colors[vals[f]]}" '
        f'title="{html.escape(feature_name(f, lang) + ": " + value_label(vals[f], f, lang))}"></i>'
        for f in FEATURE_VALUES
    )
    legend = (
        f'<em style="--c:{COLOR_PHISH}">{t["legend_phish"]}</em>'
        f'<em style="--c:{COLOR_MID}">{t["legend_mid"]}</em>'
        f'<em style="--c:{COLOR_LEGIT}">{t["legend_legit"]}</em>'
    )

    # one line per tag, no indentation, so Markdown does not treat it as a code block
    return (
        f'<div class="verdict" style="box-shadow:0 30px 60px -34px {color}">'
        f'<div class="verdict-label">{t["prob_label"]}</div>'
        f'{gauge_svg(prob, color)}'
        f'<div class="verdict-pct">{prob * 100:.1f}%</div>'
        f'<div class="verdict-pill" style="color:{color};background:{color}26;border:1px solid {color}66">{title}</div>'
        '<div class="verdict-stats">'
        f'<div class="vstat"><b style="color:{color}">{level}</b><span>{t["stat_risk"]}</span></div>'
        f'<div class="vstat"><b>{n_signals}/30</b><span>{t["stat_signs"]}</span></div>'
        f'<div class="vstat"><b>50%</b><span>{t["stat_threshold"]}</span></div>'
        '</div>'
        f'<div class="map-title">{t["map_title"]}</div>'
        f'<div class="map">{cells}</div>'
        f'<div class="map-legend">{legend}</div>'
        '</div>'
    )


def info_cards_html(t):
    def icon(path):
        return (
            '<div class="info-icon"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0F766E" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{path}</svg></div>'
        )

    model_icon = icon('<path d="M12 3v6M12 9l-5 5M12 9l5 5M7 14v6M17 14v6"/><circle cx="12" cy="3" r="1.2"/>'
                      '<circle cx="7" cy="20" r="1.2"/><circle cx="17" cy="20" r="1.2"/>')
    how_icon = icon('<circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/>')
    limit_icon = icon('<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.4"/>')
    limits = "".join(f"<li>{line}</li>" for line in t["limits"])
    return [
        f'<div class="info-card">{model_icon}<h3>{t["about_model_title"]}</h3><p>{t["about_model_text"]}</p></div>',
        f'<div class="info-card">{how_icon}<h3>{t["about_how_title"]}</h3><p>{t["about_how_text"]}</p></div>',
        f'<div class="info-card">{limit_icon}<h3>{t["limits_title"]}</h3><ul>{limits}</ul></div>',
    ]


def results_table_html(t):
    best = [max(RESULTS[m][i] for m in RESULTS) for i in range(len(METRICS))]
    head = f'<th>{t["col_model"]}</th>' + "".join(f'<th>{t["metric_names"][m]}</th>' for m in METRICS)
    rows = ""
    for model_name, scores in RESULTS.items():
        badge = f'<span class="badge">{t["best"]}</span>' if model_name == "Random Forest" else ""
        cells = "".join(
            f'<td class="{"best" if score == best[i] else ""}">{score:.4f}</td>' for i, score in enumerate(scores)
        )
        rows += f'<tr><td class="name">{t["model_names"][model_name]}{badge}</td>{cells}</tr>'
    return (
        f'<div class="panel"><h3>{t["results_title"]}</h3><p class="sub">{t["results_sub"]}</p>'
        f'<div class="table-wrap"><table class="cmp"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></div>'
    )


def importance_html(pairs, t):
    """pairs: list of (indicator name, importance 0-1), already sorted from largest to smallest."""
    top = max(v for _, v in pairs)
    rows = "".join(
        f'<div class="row"><div class="name">{html.escape(name)}</div>'
        f'<div class="track"><div class="fill" style="width:{value / top * 100:.1f}%"></div></div>'
        f'<div class="val">{value * 100:.1f}%</div></div>'
        for name, value in pairs
    )
    return (
        f'<div class="panel"><h3>{t["importance_title"]}</h3><p class="sub">{t["importance_sub"]}</p>'
        f'<div class="bars">{rows}</div></div>'
    )


# ---------------------------------------------------------------------------
# Model loading (cached): use the saved model if it exists,
# otherwise train the same Random Forest from train.csv
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    if not TRAIN_PATH.exists():
        return None

    train = pd.read_csv(TRAIN_PATH)
    X_train = train.drop(columns="Result")
    y_train = train["Result"]
    # same tuned settings as Part 16 of the notebook
    model = RandomForestClassifier(
        n_estimators=100, max_depth=20, min_samples_leaf=1, max_features="sqrt", random_state=42
    )
    model.fit(X_train, y_train)
    return model


@st.cache_data
def load_test_samples():
    if not TEST_PATH.exists():
        return None
    return pd.read_csv(TEST_PATH)


# ---------------------------------------------------------------------------
# Session state: the chosen values live in st.session_state["vals"].
# Widgets get a new key whenever "version" changes, so loading an example,
# resetting, or switching language always shows the right values.
# ---------------------------------------------------------------------------
def init_state():
    if "vals" not in st.session_state:
        st.session_state["vals"] = {f: 1 for f in FEATURE_VALUES}
        st.session_state["version"] = 0
        st.session_state["example"] = None
    st.session_state.setdefault("lang_choice", "English")
    # a segmented control can be un-selected by clicking it again: restore the last language
    if st.session_state["lang_choice"] is None:
        st.session_state["lang_choice"] = st.session_state.get("lang_last", "English")


def sync_value(feature, widget_key):
    st.session_state["vals"][feature] = st.session_state[widget_key]


def reset_inputs():
    st.session_state["vals"] = {f: 1 for f in FEATURE_VALUES}
    st.session_state["version"] += 1
    st.session_state["example"] = None


def load_example(label):
    """Fill the inputs with a random test-set website (label 1 = phishing, 0 = legitimate)."""
    samples = load_test_samples()
    if samples is None:
        return
    row = samples[samples["Result"] == label].sample(1).iloc[0]
    values = {f: int(row[f]) for f in FEATURE_VALUES}
    st.session_state["vals"] = values
    st.session_state["version"] += 1
    st.session_state["example"] = {"label": label, "values": dict(values)}


def render_input(feature, lang):
    options = FEATURE_VALUES[feature]
    widget_key = f"w_{feature}_{lang}_{st.session_state['version']}"
    st.selectbox(
        feature_name(feature, lang),
        options,
        index=options.index(st.session_state["vals"][feature]),
        key=widget_key,
        format_func=lambda v, f=feature: value_label(v, f, lang),
        help=feature_help(feature, lang),
        on_change=sync_value,
        args=(feature, widget_key),
    )


def card(key):
    """A styled container (falls back to a bordered container on older Streamlit versions)."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container(border=True)


def language_switch():
    options = ["English", "العربية"]
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(
            "Language / اللغة", options, key="lang_choice", label_visibility="collapsed"
        )
    else:
        choice = st.radio(
            "Language / اللغة", options, horizontal=True, key="lang_choice", label_visibility="collapsed"
        )
    choice = choice or st.session_state.get("lang_last", "English")
    st.session_state["lang_last"] = choice
    return "ar" if choice == "العربية" else "en"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Phishing Detector | كاشف التصيّد", page_icon="🛡️", layout="wide")
    init_state()

    nav_col, lang_col = st.columns([4, 2.4])
    with lang_col:
        lang = language_switch()
    t = UI[lang]

    st.markdown(build_css(lang), unsafe_allow_html=True)
    with nav_col:
        st.markdown(brand_html(t), unsafe_allow_html=True)
    st.markdown(hero_html(t), unsafe_allow_html=True)

    model = load_model()
    if model is None:
        st.error(t["model_missing"])
        st.stop()

    feature_order = list(getattr(model, "feature_names_in_", FEATURE_VALUES.keys()))
    tab_predict, tab_about = st.tabs([t["tab_predict"], t["tab_about"]])

    # ----------------------------- Predict tab -----------------------------
    with tab_predict:
        st.write(t["intro"])

        samples_available = load_test_samples() is not None
        b1, b2, b3, _ = st.columns([1.5, 1.6, 1, 3])
        b1.button(t["btn_phish"], key="btn_phish", on_click=load_example, args=(1,), disabled=not samples_available)
        b2.button(t["btn_legit"], key="btn_legit", on_click=load_example, args=(0,), disabled=not samples_available)
        b3.button(t["btn_reset"], key="btn_reset", on_click=reset_inputs)

        left, right = st.columns([3, 2], gap="large")

        with left:
            with card("inputs_card"):
                st.markdown(
                    f'<div class="sec-title">{t["key_title"]}</div><div class="sec-sub">{t["key_sub"]}</div>',
                    unsafe_allow_html=True,
                )
                cols = st.columns(2)
                for i, feature in enumerate(TOP_FEATURES):
                    with cols[i % 2]:
                        render_input(feature, lang)

                with st.expander(t["more"].format(n=len(OTHER_FEATURES))):
                    cols = st.columns(2)
                    for i, feature in enumerate(OTHER_FEATURES):
                        with cols[i % 2]:
                            render_input(feature, lang)

        # Build the input row in the exact column order used for training
        vals = st.session_state["vals"]
        input_df = pd.DataFrame([[vals[f] for f in feature_order]], columns=feature_order)

        # Predicted probability of the phishing class (label 1)
        phishing_prob = float(model.predict_proba(input_df)[0][1])

        with right:
            st.markdown(verdict_html(phishing_prob, vals, lang), unsafe_allow_html=True)

            example = st.session_state.get("example")
            if example and example["values"] == vals:
                truth = t["truth_phishing"] if example["label"] == 1 else t["truth_legitimate"]
                st.info(t["example_info"].format(truth=truth))

            st.caption(t["disclaimer"])

    # ----------------------------- About tab -------------------------------
    with tab_about:
        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        cols = st.columns(3, gap="large")
        for col, card_html in zip(cols, info_cards_html(t)):
            col.markdown(card_html, unsafe_allow_html=True)

        st.markdown(results_table_html(t), unsafe_allow_html=True)

        importance = pd.Series(model.feature_importances_, index=feature_order).sort_values(ascending=False)
        pairs = [(feature_name(f, lang), float(v)) for f, v in importance.head(10).items()]
        st.markdown(importance_html(pairs, t), unsafe_allow_html=True)

    st.markdown(f'<div class="footer">{t["footer"]}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
