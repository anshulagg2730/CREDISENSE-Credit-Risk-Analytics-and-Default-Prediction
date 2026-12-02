import os, json, joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="CREDISENSE | Credit Risk Intelligence", page_icon="💳", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_catboost_model.joblib")
CONFIG_PATH = os.path.join(BASE_DIR, "catboost_config.json")

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "AVG_BILL_AMT", "AVG_PAYMENT_AMT", "TOTAL_BILL_AMT", "TOTAL_PAYMENT_AMT",
    "PAYMENT_TO_BILL_RATIO", "MAX_REPAYMENT_STATUS", "MONTHS_WITH_DELAY",
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--navy:#0b1730;--cyan:#24c6dc;--line:#e5ebf4}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(180deg,#f7faff,#f1f6fc);color:#14233d}
[data-testid="stHeader"]{height:3rem;min-height:3rem;background:transparent}
[data-testid="stToolbar"]{visibility:visible}
/* Hide only Streamlit's owner-only edit/source controls where exposed. */
[data-testid="stToolbar"] [aria-label*="edit" i],
[data-testid="stToolbar"] [title*="edit" i],
[data-testid="stToolbar"] [data-testid*="edit" i],
[data-testid="stToolbar"] a[href*="/edit"],
[data-testid="stToolbar"] [aria-label*="GitHub" i],
[data-testid="stToolbar"] [title*="GitHub" i],
[data-testid="stToolbar"] [aria-label*="source" i],
[data-testid="stToolbar"] [title*="source" i]{display:none!important}
[data-testid="stSidebarCollapsedControl"]{
    display:flex!important;visibility:visible!important;opacity:1!important;
    pointer-events:auto!important;z-index:999999!important;
    position:fixed!important;top:.45rem!important;left:.45rem!important;
}
[data-testid="stMainBlockContainer"]{padding-top:.35rem!important}
.block-container{padding-top:.35rem!important;padding-bottom:2rem;max-width:1450px}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1730,#173765)}
section[data-testid="stSidebar"] *{color:#edf5ff!important}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{background:#ffffff0d;border:1px solid #ffffff18;border-radius:10px;padding:8px 11px;margin:4px 0}
.brand{font-family:Manrope,sans-serif;font-size:25px;font-weight:800;letter-spacing:3px;color:white}
.brand-sub{color:#91acd0;font-size:10px;letter-spacing:2px;font-weight:700}
.status{margin-top:20px;border:1px solid #4bdcbe66;background:#24c6aa19;color:#8ff0d5;padding:9px 12px;border-radius:10px;font-size:12px;font-weight:700}
.hero{background:linear-gradient(118deg,#0b1730,#173765 68%,#087f9b);padding:32px 34px;border-radius:22px;color:white;box-shadow:0 14px 34px #0e274d22;margin-bottom:22px}
.kicker{color:#75e4ed;font-size:10px;letter-spacing:2.3px;font-weight:800;margin-bottom:9px}
.hero h1{font-family:Manrope,sans-serif;font-size:clamp(27px,3vw,38px);line-height:1.15;font-weight:800;margin:0 0 10px;color:white}
.hero p{color:#d2e0f4;font-size:14px;max-width:780px;line-height:1.6;margin:0}
.section{font-family:Manrope,sans-serif;font-size:20px;font-weight:800;color:#142642;margin:22px 0 12px}
.metric{background:white;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 5px 18px #1730530b;min-height:110px}
.ml{color:#73829a;font-size:11px;font-weight:700;letter-spacing:1px;text-transform:uppercase}
.mv{color:#142642;font-family:Manrope,sans-serif;font-size:25px;font-weight:800;margin-top:8px}
.mn{color:#8492a8;font-size:11px;margin-top:3px}
.tile{background:white;border:1px solid var(--line);border-radius:15px;padding:19px;min-height:125px;box-shadow:0 5px 16px #17305309}
.tile h4{font-family:Manrope,sans-serif;color:#172b49;margin:7px 0;font-size:15px}
.tile p{color:#73829a;font-size:12px;line-height:1.5;margin:0}
.result{border-radius:17px;padding:22px;color:white;background:linear-gradient(115deg,#102344,#1b4774)}
.low{background:linear-gradient(115deg,#087e70,#19a58e)}.medium{background:linear-gradient(115deg,#9b6811,#d59a2b)}.high{background:linear-gradient(115deg,#8f2639,#cf4960)}
.footer{margin-top:35px;border-radius:17px;padding:24px;text-align:center;color:white;background:linear-gradient(120deg,#0b1730,#173665)}
.footer strong{font-family:Manrope,sans-serif;font-size:23px;letter-spacing:3px}
.footer small{display:block;color:#b7c8e0;margin-top:9px}
div.stButton>button{border:0;border-radius:10px;background:linear-gradient(100deg,#1765c8,#11a9bd);color:white;font-weight:700}
div[data-testid="stForm"]{background:white;border:1px solid var(--line);border-radius:16px;padding:18px}
/* Compact Help control aligned on the same top row as Streamlit's toolbar. */
.st-key-top_help_toolbar{
    position:fixed!important;top:.22rem!important;right:2.55rem!important;
    z-index:1000000!important;width:50px!important;min-width:50px!important;
    margin:0!important;padding:0!important;
}
.st-key-top_help_toolbar [data-testid="stButton"]{width:50px!important;margin:0!important;padding:0!important}
.st-key-top_help_toolbar button{
    width:50px!important;min-width:50px!important;min-height:27px!important;height:27px!important;
    padding:2px 4px!important;border:1px solid #cfe0f3!important;border-radius:8px!important;
    background:#eaf3ff!important;color:#1765c8!important;font-size:11px!important;
    font-weight:700!important;box-shadow:none!important;white-space:nowrap!important;
}
.st-key-top_help_toolbar button:hover{background:#dcecff!important;border-color:#9fc5ef!important}
@media(max-width:700px){
    .st-key-top_help_toolbar{right:2.45rem!important;top:.2rem!important;width:43px!important;min-width:43px!important}
    .st-key-top_help_toolbar [data-testid="stButton"],.st-key-top_help_toolbar button{width:43px!important;min-width:43px!important}
    .st-key-top_help_toolbar button{font-size:10px!important}
}
</style>
""", unsafe_allow_html=True)

def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="ml">{label}</div><div class="mv">{value}</div><div class="mn">{note}</div></div>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_csv(filename):
    path = os.path.join(BASE_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None


def build_risk_report_pdf(customer_data, probability, prediction, risk, threshold):
    """Create a downloadable PDF summary for the latest customer assessment."""
    from io import BytesIO
    from datetime import datetime
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("CREDISENSE_Title", parent=styles["Title"],
                                 textColor=colors.HexColor("#0b1730"), fontSize=22, spaceAfter=5)
    subtitle_style = ParagraphStyle("CREDISENSE_Subtitle", parent=styles["Normal"],
                                    textColor=colors.HexColor("#55708f"), fontSize=9, spaceAfter=14)
    heading_style = ParagraphStyle("CREDISENSE_Heading", parent=styles["Heading2"],
                                   textColor=colors.HexColor("#087f9b"), fontSize=12, spaceBefore=10, spaceAfter=7)
    story = [Paragraph("CREDISENSE", title_style),
             Paragraph("Credit Card Default Risk Assessment Report", subtitle_style),
             Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}", styles["Normal"]),
             Spacer(1, 10)]

    result_rows = [
        ["Assessment Metric", "Result"],
        ["Risk category", f"{risk} RISK"],
        ["Estimated default probability", f"{probability:.2%}"],
        ["Predicted class", f"{prediction} ({'Default' if prediction == 1 else 'No Default'})"],
        ["Decision threshold", f"{threshold:.2f}"],
    ]
    result_table = Table(result_rows, colWidths=[82*mm, 82*mm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0b1730")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#f4f8fc")),
        ("TEXTCOLOR", (0,1), (-1,-1), colors.HexColor("#14233d")),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#dce5ef")),
        ("PADDING", (0,0), (-1,-1), 8),
    ]))
    story += [Paragraph("Prediction Summary", heading_style), result_table,
              Paragraph("Customer Input Summary", heading_style)]

    display_names = {
        "LIMIT_BAL":"Credit limit", "SEX":"Sex code", "EDUCATION":"Education code",
        "MARRIAGE":"Marriage code", "AGE":"Age", "PAY_0":"Latest repayment status",
        "PAY_2":"Repayment status (month -2)", "PAY_3":"Repayment status (month -3)",
        "PAY_4":"Repayment status (month -4)", "PAY_5":"Repayment status (month -5)",
        "PAY_6":"Repayment status (month -6)",
    }
    input_rows = [["Input", "Value"]]
    for key, value in customer_data.items():
        if key.startswith("BILL_AMT") or key.startswith("PAY_AMT"):
            continue
        input_rows.append([display_names.get(key, key.replace("_", " ").title()), str(value)])
    input_table = Table(input_rows, colWidths=[82*mm, 82*mm], repeatRows=1)
    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#173765")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f4f8fc")]),
        ("TEXTCOLOR", (0,1), (-1,-1), colors.HexColor("#14233d")),
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#dce5ef")),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story += [input_table, Spacer(1, 12),
              Paragraph("Disclaimer: This report is generated by a machine-learning decision-support demonstration. Predictions are estimates and should not be the sole basis for lending decisions.", styles["Italic"])]
    doc.build(story)
    return buffer.getvalue()


def navigate_to(target_page):
    # The Help action is a top-right in-app control, not a sidebar workspace item.
    if target_page == "Help & User Guide":
        st.session_state["show_help_guide"] = True
    else:
        st.session_state["show_help_guide"] = False
        st.session_state["page_nav"] = target_page


def clear_help_mode():
    # Selecting a workspace item in the sidebar returns to that workspace page.
    st.session_state["show_help_guide"] = False


TRANSLATIONS = {
    "Language / भाषा": "Language / भाषा",
    "📄 Download Risk Report (PDF)": "📄 जोखिम रिपोर्ट डाउनलोड करें (PDF)",
    "Credit Card Default Risk Prediction": "क्रेडिट कार्ड डिफॉल्ट जोखिम पूर्वानुमान",
    "WORKSPACE": "कार्य क्षेत्र",
    "Overview": "अवलोकन",
    "Customer Assessment": "ग्राहक मूल्यांकन",
    "Model Insights": "मॉडल जानकारी",
    "Feature Intelligence": "फीचर विश्लेषण",
    "Empowering Smarter Financial Futures.": "बेहतर वित्तीय भविष्य की दिशा में।",
    "← Back to Overview": "← अवलोकन पर वापस जाएँ",
    "CREDIT RISK ANALYTICS PLATFORM": "क्रेडिट जोखिम विश्लेषण प्लेटफ़ॉर्म",
    "Understand risk. Make smarter decisions.": "जोखिम समझें। बेहतर निर्णय लें।",
    "A machine-learning powered workspace to assess credit card default risk, explore model performance and understand the signals behind predictions.": "क्रेडिट कार्ड डिफॉल्ट जोखिम का मूल्यांकन करें, मॉडल प्रदर्शन देखें और पूर्वानुमान के मुख्य संकेत समझें।",
    "Selected model": "चयनित मॉडल",
    "Trained classification pipeline": "प्रशिक्षित वर्गीकरण पाइपलाइन",
    "Decision threshold": "निर्णय सीमा",
    "Saved configuration": "सहेजी गई सेटिंग",
    "Input variables": "इनपुट फीचर्स",
    "Original + engineered features": "मूल और तैयार किए गए फीचर्स",
    "Prediction type": "पूर्वानुमान प्रकार",
    "Binary": "दो श्रेणियाँ",
    "Default / No default": "डिफॉल्ट / डिफॉल्ट नहीं",
    "Explore your workspace": "अपने कार्य क्षेत्र को देखें",
    "Enter customer details, repayment history and account amounts to generate a risk assessment.": "जोखिम मूल्यांकन के लिए ग्राहक विवरण, भुगतान इतिहास और खाते की राशि दर्ज करें।",
    "Open Customer Assessment →": "ग्राहक मूल्यांकन खोलें →",
    "Review the saved model comparison and threshold evaluation results.": "मॉडल तुलना और निर्णय सीमा के परिणाम देखें।",
    "Open Model Insights →": "मॉडल जानकारी खोलें →",
    "Explore feature importance values from the trained model.": "प्रशिक्षित मॉडल में महत्वपूर्ण फीचर्स देखें।",
    "Open Feature Intelligence →": "फीचर विश्लेषण खोलें →",
    "The saved CatBoost pipeline is loaded and ready to evaluate customer inputs.": "CatBoost मॉडल ग्राहक विवरण का मूल्यांकन करने के लिए तैयार है।",
    "Go to Customer Assessment →": "ग्राहक मूल्यांकन पर जाएँ →",
    "Decision-support demonstration: predictions are model estimates and should not be the sole basis for lending decisions.": "यह निर्णय-सहायता डेमो है। पूर्वानुमान मॉडल के अनुमान हैं; ऋण निर्णय केवल इनके आधार पर न लें।",
    "INDIVIDUAL CUSTOMER WORKFLOW": "व्यक्तिगत ग्राहक प्रक्रिया",
    "Customer risk assessment": "ग्राहक जोखिम मूल्यांकन",
    "Enter the customer profile, repayment history and account amounts. The saved model pipeline calculates the prediction.": "ग्राहक प्रोफ़ाइल, भुगतान इतिहास और खाते की राशि दर्ज करें। मॉडल इनके आधार पर पूर्वानुमान देगा।",
    "01 · Customer profile": "01 · ग्राहक प्रोफ़ाइल",
    "Credit limit (LIMIT_BAL)": "क्रेडिट सीमा (LIMIT_BAL)",
    "Sex": "लिंग",
    "Male (1)": "पुरुष (1)",
    "Female (2)": "महिला (2)",
    "Education": "शिक्षा",
    "Marriage": "वैवाहिक स्थिति",
    "Age": "आयु",
    "02 · Repayment status": "02 · भुगतान स्थिति",
    "03 · Billing amounts": "03 · बिल राशि",
    "04 · Previous payments": "04 · पिछले भुगतान",
    "⚡  Calculate customer risk": "⚡  ग्राहक जोखिम की गणना करें",
    "Assessment result": "मूल्यांकन परिणाम",
    "CUSTOMER RISK CATEGORY": "ग्राहक जोखिम श्रेणी",
    "LOW": "कम",
    "MEDIUM": "मध्यम",
    "HIGH": "उच्च",
    "RISK": "जोखिम",
    "Estimated default probability": "डिफॉल्ट की अनुमानित संभावना",
    "Default probability": "डिफॉल्ट संभावना",
    "Model probability for class 1": "क्लास 1 की मॉडल संभावना",
    "Predicted class": "अनुमानित क्लास",
    "1 = Default · 0 = No default": "1 = डिफॉल्ट · 0 = डिफॉल्ट नहीं",
    "Classification rule: class 1 when probability ≥ ": "वर्गीकरण नियम: यदि संभावना ≥ ",
    "; otherwise class 0.": " हो तो क्लास 1, अन्यथा क्लास 0।",
    "The model classifies this input as default at the configured threshold.": "निर्धारित सीमा के अनुसार मॉडल इस इनपुट को डिफॉल्ट वर्ग में रखता है।",
    "The model classifies this input as non-default at the configured threshold.": "निर्धारित सीमा के अनुसार मॉडल इस इनपुट को नॉन-डिफॉल्ट वर्ग में रखता है।",
    "⬇️ Download assessment data (CSV)": "⬇️ मूल्यांकन डेटा डाउनलोड करें (CSV)",
    "MODEL PERFORMANCE WORKSPACE": "मॉडल प्रदर्शन कार्य क्षेत्र",
    "Model insights": "मॉडल जानकारी",
    "Explore the saved model comparison and threshold evaluation results from your project analysis.": "प्रोजेक्ट विश्लेषण से मॉडल तुलना और निर्णय सीमा के परिणाम देखें।",
    "Model comparison": "मॉडल तुलना",
    "Compare models using": "मॉडल की तुलना करें",
    "Threshold evaluation": "निर्णय सीमा मूल्यांकन",
    "advanced_model_comparison.csv was not found or contains no rows.": "advanced_model_comparison.csv फ़ाइल नहीं मिली या खाली है।",
    "optimized_threshold_comparison.csv was not found or contains no rows.": "optimized_threshold_comparison.csv फ़ाइल नहीं मिली या खाली है।",
    "Selected threshold is read from catboost_config.json: ": "चयनित निर्णय सीमा catboost_config.json से ली गई है: ",
    ". This app does not retrain the model.": "। यह ऐप मॉडल को दोबारा प्रशिक्षित नहीं करता।",
    "MODEL EXPLAINABILITY WORKSPACE": "मॉडल व्याख्या कार्य क्षेत्र",
    "Feature intelligence": "फीचर विश्लेषण",
    "Explore the saved feature-importance analysis to understand which variables contributed most to the trained model.": "देखें कि प्रशिक्षित मॉडल के परिणाम में किन फीचर्स का सबसे अधिक योगदान रहा।",
    "catboost_feature_importance.csv was not found or contains no rows.": "catboost_feature_importance.csv फ़ाइल नहीं मिली या खाली है।",
    "The feature-importance CSV must contain Feature and Importance columns.": "फीचर इम्पोर्टेंस CSV में Feature और Importance कॉलम होने चाहिए।",
    "Number of features to display": "दिखाने के लिए फीचर्स की संख्या",
    "Available features": "उपलब्ध फीचर्स",
    "Saved CatBoost importance file": "CatBoost की सहेजी गई इम्पोर्टेंस फ़ाइल",
    "Top feature": "सबसे महत्वपूर्ण फीचर",
    "View complete feature-importance table": "पूरी फीचर इम्पोर्टेंस तालिका देखें",
    "⬇️ Download feature importance (CSV)": "⬇️ फीचर इम्पोर्टेंस डाउनलोड करें (CSV)",
    "Credit Card Default Risk Prediction": "क्रेडिट कार्ड डिफॉल्ट जोखिम पूर्वानुमान",
    "Powered by Python · CatBoost · Streamlit": "Python · CatBoost · Streamlit द्वारा संचालित",
    "Help & User Guide": "सहायता और उपयोगकर्ता गाइड",
    "Learn how to use CREDISENSE and understand its results.": "CREDISENSE का उपयोग करना और इसके परिणाम समझना सीखें।",
    "CREDISENSE User Guide": "CREDISENSE उपयोगकर्ता गाइड",
    "A quick guide to customer assessment, model results and reports.": "ग्राहक मूल्यांकन, मॉडल परिणाम और रिपोर्ट के लिए एक आसान गाइड।",
    "1. Assess a customer": "1. ग्राहक का मूल्यांकन करें",
    "Open Customer Assessment and enter the customer's credit limit, profile, repayment status, bills and previous payments. Then select Calculate customer risk.": "ग्राहक मूल्यांकन खोलें और क्रेडिट सीमा, प्रोफ़ाइल, भुगतान स्थिति, बिल और पिछले भुगतान दर्ज करें। फिर ग्राहक जोखिम की गणना करें चुनें।",
    "2. Understand the result": "2. परिणाम समझें",
    "Default probability is the model-estimated probability for class 1. The predicted class uses the saved decision threshold of 0.62: probability at or above 0.62 is class 1 (Default); below 0.62 is class 0 (No Default).": "डिफॉल्ट संभावना क्लास 1 के लिए मॉडल का अनुमान है। अनुमानित क्लास 0.62 की निर्धारित निर्णय सीमा पर आधारित है: 0.62 या उससे अधिक संभावना क्लास 1 (डिफॉल्ट) है; इससे कम क्लास 0 (डिफॉल्ट नहीं) है।",
    "Risk bands are separate from the binary prediction threshold:": "जोखिम स्तर, बाइनरी पूर्वानुमान सीमा से अलग हैं:",
    "LOW: below 20% · MEDIUM: 20% to below 35% · HIGH: 35% or above.": "कम: 20% से कम · मध्यम: 20% से 35% से कम · उच्च: 35% या अधिक।",
    "3. Download a report": "3. रिपोर्ट डाउनलोड करें",
    "After a successful assessment, use Download Risk Report (PDF) to save a summary of the prediction, probability, risk category, threshold and customer input summary.": "सफल मूल्यांकन के बाद Download Risk Report (PDF) चुनकर पूर्वानुमान, संभावना, जोखिम श्रेणी, निर्णय सीमा और ग्राहक इनपुट का सारांश डाउनलोड करें।",
    "4. Explore model information": "4. मॉडल की जानकारी देखें",
    "Model Insights shows the saved model comparison and threshold evaluation. Feature Intelligence shows the saved CatBoost feature-importance analysis.": "मॉडल जानकारी में सहेजी गई मॉडल तुलना और निर्णय सीमा मूल्यांकन दिखता है। फीचर विश्लेषण में CatBoost का सहेजा गया फीचर इम्पोर्टेंस विश्लेषण दिखता है।",
    "Important note": "महत्वपूर्ण सूचना",
    "CREDISENSE is a machine-learning decision-support demonstration. Predictions are estimates and should not be the sole basis for lending decisions. The app uses the saved model; it does not retrain the model during assessment.": "CREDISENSE एक मशीन-लर्निंग निर्णय-सहायता डेमो है। पूर्वानुमान अनुमान हैं और ऋण निर्णय केवल इनके आधार पर नहीं लेने चाहिए। ऐप सहेजे गए मॉडल का उपयोग करता है; मूल्यांकन के दौरान मॉडल को दोबारा प्रशिक्षित नहीं करता।",
    "Open Help & User Guide →": "सहायता और उपयोगकर्ता गाइड खोलें →",
    "A quick guide to using the application.": "ऐप का उपयोग करने के लिए एक आसान गाइड।",
}
def tr(text):
    if st.session_state.get("language", "English") == "हिन्दी":
        return TRANSLATIONS.get(text, text)
    return text


if "page_nav" not in st.session_state:
    st.session_state["page_nav"] = "Overview"

if not os.path.exists(MODEL_PATH) or not os.path.exists(CONFIG_PATH):
    st.error("Model/config file missing. Keep app.py, final_catboost_model.joblib and catboost_config.json in the same folder.")
    st.stop()
try:
    model = load_model()
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)
    threshold = float(config["optimal_threshold"])
except Exception as exc:
    st.error(f"Unable to load saved model/config: {exc}")
    st.stop()

with st.sidebar:
    st.markdown('<div class="brand">CREDISENSE</div><div class="brand-sub">CREDIT RISK INTELLIGENCE</div><div class="status">● &nbsp; CATBOOST MODEL LOADED</div>', unsafe_allow_html=True)
    language = st.selectbox("Language / भाषा", ["English", "हिन्दी"], key="language")
    st.caption(tr("Credit Card Default Risk Prediction"))
    st.markdown("---")
    pages = ["Overview", "Customer Assessment", "Model Insights", "Feature Intelligence"]
    page = st.radio(tr("WORKSPACE"), pages, format_func=lambda value: tr(value), key="page_nav", on_change=clear_help_mode)
    st.markdown("---")
    st.caption(tr("Empowering Smarter Financial Futures."))
    st.caption("Python · CatBoost · Streamlit")

# Compact Help action visually aligned with the native Share / Star / menu row.
# It is a normal app control; Streamlit's native toolbar remains untouched.
with st.container(key="top_help_toolbar"):
    st.button("❔ Help", key="top_help_guide", on_click=navigate_to,
              args=("Help & User Guide",), use_container_width=True)

if st.session_state.get("show_help_guide", False):
    page = "Help & User Guide"

# Persistent in-page navigation: every inner page gets a clear way home.
if page != "Overview":
    back_col, spacer_col = st.columns([1, 7])
    with back_col:
        st.button(
            tr("← Back to Overview"),
            key="back_to_overview",
            on_click=navigate_to,
            args=("Overview",),
            use_container_width=True,
        )

if page == "Overview":
    hero(tr("CREDIT RISK ANALYTICS PLATFORM"), tr("Understand risk. Make smarter decisions."), tr("A machine-learning powered workspace to assess credit card default risk, explore model performance and understand the signals behind predictions."))
    a,b,c,d = st.columns(4)
    with a: metric(tr("Selected model"), "CatBoost", tr("Trained classification pipeline"))
    with b: metric(tr("Decision threshold"), f"{threshold:.2f}", tr("Saved configuration"))
    with c: metric(tr("Input variables"), "30", tr("Original + engineered features"))
    with d: metric(tr("Prediction type"), tr("Binary"), tr("Default / No default"))
    st.markdown(f'<div class="section">{tr("Explore your workspace")}</div>', unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        st.markdown(f'<div class="tile">🧾<h4>{tr("Customer Assessment")}</h4><p>{tr("Enter customer details, repayment history and account amounts to generate a risk assessment.")}</p></div>', unsafe_allow_html=True)
        st.button(tr("Open Customer Assessment →"), key="go_assessment", use_container_width=True,
                  on_click=navigate_to, args=("Customer Assessment",))
        st.markdown(f'<div class="tile">📊<h4>{tr("Model Insights")}</h4><p>{tr("Review the saved model comparison and threshold evaluation results.")}</p></div>', unsafe_allow_html=True)
        st.button(tr("Open Model Insights →"), key="go_insights", use_container_width=True,
                  on_click=navigate_to, args=("Model Insights",))
    with y:
        st.markdown(f'<div class="tile">🧠<h4>{tr("Feature Intelligence")}</h4><p>{tr("Explore feature importance values from the trained model.")}</p></div>', unsafe_allow_html=True)
        st.button(tr("Open Feature Intelligence →"), key="go_features", use_container_width=True,
                  on_click=navigate_to, args=("Feature Intelligence",))
        st.markdown(f'<div class="tile">⚡<h4>Prediction Engine</h4><p>{tr("The saved CatBoost pipeline is loaded and ready to evaluate customer inputs.")}</p></div>', unsafe_allow_html=True)
        st.button(tr("Go to Customer Assessment →"), key="go_prediction", use_container_width=True,
                  on_click=navigate_to, args=("Customer Assessment",))
    st.info(tr("Decision-support demonstration: predictions are model estimates and should not be the sole basis for lending decisions."))

elif page == "Customer Assessment":
    hero(tr("INDIVIDUAL CUSTOMER WORKFLOW"), tr("Customer risk assessment"), tr("Enter the customer profile, repayment history and account amounts. The saved model pipeline calculates the prediction."))
    with st.form("customer_form"):
        st.markdown("#### " + tr("01 · Customer profile"))
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: limit_bal = st.number_input(tr("Credit limit (LIMIT_BAL)"), min_value=0, value=50000, step=5000)
        with c2: sex = st.selectbox(tr("Sex"), [1,2], format_func=lambda x: tr("Male (1)") if x==1 else tr("Female (2)"))
        with c3: education = st.selectbox(tr("Education"), [1,2,3,4,5,6], index=1)
        with c4: marriage = st.selectbox(tr("Marriage"), [1,2,3])
        with c5: age = st.number_input(tr("Age"), min_value=18, max_value=100, value=30)
        st.markdown("---")
        st.markdown("#### " + tr("02 · Repayment status"))
        pay_names = ["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]
        pay_values = {}
        cols = st.columns(6)
        for col,name in zip(cols,pay_names):
            with col:
                pay_values[name] = st.selectbox(name, list(range(-2,10)), index=2, key=f"p_{name}")
        st.markdown("---")
        st.markdown("#### " + tr("03 · Billing amounts"))
        bill_values = {}
        cols = st.columns(3)
        for i,col in enumerate(cols,1):
            with col:
                bill_values[f"BILL_AMT{i}"] = st.number_input(f"BILL_AMT{i}", value=0, step=1000, key=f"b_{i}")
                bill_values[f"BILL_AMT{i+3}"] = st.number_input(f"BILL_AMT{i+3}", value=0, step=1000, key=f"b_{i+3}")
        st.markdown("---")
        st.markdown("#### " + tr("04 · Previous payments"))
        payment_values = {}
        cols = st.columns(3)
        for i,col in enumerate(cols,1):
            with col:
                payment_values[f"PAY_AMT{i}"] = st.number_input(f"PAY_AMT{i}", value=0, step=1000, key=f"pm_{i}")
                payment_values[f"PAY_AMT{i+3}"] = st.number_input(f"PAY_AMT{i+3}", value=0, step=1000, key=f"pm_{i+3}")
        submitted = st.form_submit_button(tr("⚡  Calculate customer risk"), use_container_width=True)

    if submitted:
        repayments = [pay_values[n] for n in pay_names]
        bills = [bill_values[f"BILL_AMT{i}"] for i in range(1,7)]
        payments = [payment_values[f"PAY_AMT{i}"] for i in range(1,7)]
        avg_bill = float(np.mean(bills))
        avg_payment = float(np.mean(payments))
        total_bill = float(np.sum(bills))
        total_payment = float(np.sum(payments))
        payment_ratio = float(total_payment / total_bill) if total_bill > 0 else 0.0
        max_repayment = int(max(repayments))
        months_delay = int(sum(v > 0 for v in repayments))
        customer_data = {
            "LIMIT_BAL":limit_bal,"SEX":sex,"EDUCATION":education,"MARRIAGE":marriage,"AGE":age,
            "PAY_0":pay_values["PAY_0"],"PAY_2":pay_values["PAY_2"],"PAY_3":pay_values["PAY_3"],
            "PAY_4":pay_values["PAY_4"],"PAY_5":pay_values["PAY_5"],"PAY_6":pay_values["PAY_6"],
            **bill_values, **payment_values,
            "AVG_BILL_AMT":avg_bill,"AVG_PAYMENT_AMT":avg_payment,"TOTAL_BILL_AMT":total_bill,
            "TOTAL_PAYMENT_AMT":total_payment,"PAYMENT_TO_BILL_RATIO":payment_ratio,
            "MAX_REPAYMENT_STATUS":max_repayment,"MONTHS_WITH_DELAY":months_delay,
        }
        input_df = pd.DataFrame([[customer_data[f] for f in FEATURES]], columns=FEATURES)
        probability = float(model.predict_proba(input_df)[0][1])
        prediction = int(probability >= threshold)
        if probability < 0.20: risk, css = "LOW", "low"
        elif probability < 0.35: risk, css = "MEDIUM", "medium"
        else: risk, css = "HIGH", "high"
        st.markdown(f'<div class="section">{tr("Assessment result")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result {css}"><div style="font-size:11px;letter-spacing:2px;font-weight:800">{tr("CUSTOMER RISK CATEGORY")}</div><div style="font-size:34px;font-weight:800;margin:6px 0">{tr(risk)} {tr("RISK")}</div><div>{tr("Estimated default probability")}: {probability:.2%}</div></div>', unsafe_allow_html=True)
        r1,r2,r3 = st.columns(3)
        with r1: metric(tr("Default probability"), f"{probability:.2%}", tr("Model probability for class 1"))
        with r2: metric(tr("Predicted class"), str(prediction), tr("1 = Default · 0 = No default"))
        with r3: metric(tr("Decision threshold"), f"{threshold:.2f}", tr("Saved configuration"))
        st.progress(min(max(probability,0.0),1.0), text=tr("Estimated default probability"))
        st.caption(tr("Classification rule: class 1 when probability ≥ ") + f"{threshold:.2f}" + tr("; otherwise class 0."))
        if prediction == 1: st.warning(tr("The model classifies this input as default at the configured threshold."))
        else: st.success(tr("The model classifies this input as non-default at the configured threshold."))
        st.download_button(tr("⬇️ Download assessment data (CSV)"), pd.DataFrame([customer_data]).to_csv(index=False).encode("utf-8"), "credisense_customer_assessment.csv", "text/csv")
        st.download_button(
            tr("📄 Download Risk Report (PDF)"),
            data=build_risk_report_pdf(customer_data, probability, prediction, risk, threshold),
            file_name="CREDISENSE_Customer_Risk_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

elif page == "Model Insights":
    hero(tr("MODEL PERFORMANCE WORKSPACE"), tr("Model insights"), tr("Explore the saved model comparison and threshold evaluation results from your project analysis."))
    comparison = load_csv("advanced_model_comparison.csv")
    threshold_data = load_csv("optimized_threshold_comparison.csv")
    if comparison is not None and not comparison.empty:
        st.markdown(f'<div class="section">{tr("Model comparison")}</div>', unsafe_allow_html=True)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        metrics = [c for c in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"] if c in comparison.columns]
        if metrics:
            selected = st.selectbox(tr("Compare models using"), metrics)
            if "Model" in comparison.columns:
                fig = px.bar(comparison, x="Model", y=selected, color="Model", text_auto=".3f", title=f"{selected} by model")
                fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(family="DM Sans"), margin=dict(l=15,r=15,t=55,b=15))
                fig.update_yaxes(range=[0,1], gridcolor="#edf1f7")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(tr("advanced_model_comparison.csv was not found or contains no rows."))
    st.markdown(f'<div class="section">{tr("Threshold evaluation")}</div>', unsafe_allow_html=True)
    if threshold_data is not None and not threshold_data.empty:
        st.dataframe(threshold_data, use_container_width=True, hide_index=True)
    else:
        st.info(tr("optimized_threshold_comparison.csv was not found or contains no rows."))
    st.caption(tr("Selected threshold is read from catboost_config.json: ") + f"{threshold:.2f}" + tr(". This app does not retrain the model."))

elif page == "Feature Intelligence":
    hero(tr("MODEL EXPLAINABILITY WORKSPACE"), tr("Feature intelligence"), tr("Explore the saved feature-importance analysis to understand which variables contributed most to the trained model."))
    importance = load_csv("catboost_feature_importance.csv")
    if importance is None or importance.empty:
        st.warning(tr("catboost_feature_importance.csv was not found or contains no rows."))
    elif not {"Feature","Importance"}.issubset(importance.columns):
        st.error(tr("The feature-importance CSV must contain Feature and Importance columns."))
    else:
        importance = importance.copy()
        importance["Importance"] = pd.to_numeric(importance["Importance"], errors="coerce")
        importance = importance.dropna(subset=["Importance"]).sort_values("Importance", ascending=False)
        if not importance.empty:
            max_items = min(30,len(importance))
            count = st.slider(tr("Number of features to display"), 5, max(5,max_items), min(15,max_items))
            top = importance.head(count).sort_values("Importance",ascending=True)
            a,b = st.columns(2)
            with a: metric(tr("Available features"),str(len(importance)),tr("Saved CatBoost importance file"))
            with b: metric(tr("Top feature"),str(importance.iloc[0]["Feature"]),f"Importance: {importance.iloc[0]['Importance']:.4f}")
            fig = px.bar(top,x="Importance",y="Feature",orientation="h",text_auto=".4f",title=f"Top {count} feature importance")
            fig.update_layout(plot_bgcolor="white",paper_bgcolor="white",font=dict(family="DM Sans"),margin=dict(l=15,r=20,t=55,b=15),yaxis_title="")
            fig.update_xaxes(gridcolor="#edf1f7")
            st.plotly_chart(fig,use_container_width=True)
            with st.expander(tr("View complete feature-importance table")):
                st.dataframe(importance,use_container_width=True,hide_index=True)
            st.download_button(tr("⬇️ Download feature importance (CSV)"),importance.to_csv(index=False).encode("utf-8"),"credisense_feature_importance.csv","text/csv")

elif page == "Help & User Guide":
    hero(tr("CREDISENSE User Guide"), tr("Help & User Guide"), tr("Learn how to use CREDISENSE and understand its results."))
    st.markdown(f'<div class="section">{tr("A quick guide to customer assessment, model results and reports.")}</div>', unsafe_allow_html=True)
    with st.expander(tr("1. Assess a customer"), expanded=True):
        st.write(tr("Open Customer Assessment and enter the customer's credit limit, profile, repayment status, bills and previous payments. Then select Calculate customer risk."))
    with st.expander(tr("2. Understand the result")):
        st.write(tr("Default probability is the model-estimated probability for class 1. The predicted class uses the saved decision threshold of 0.62: probability at or above 0.62 is class 1 (Default); below 0.62 is class 0 (No Default)."))
        st.write(tr("Risk bands are separate from the binary prediction threshold:"))
        st.info(tr("LOW: below 20% · MEDIUM: 20% to below 35% · HIGH: 35% or above."))
    with st.expander(tr("3. Download a report")):
        st.write(tr("After a successful assessment, use Download Risk Report (PDF) to save a summary of the prediction, probability, risk category, threshold and customer input summary."))
    with st.expander(tr("4. Explore model information")):
        st.write(tr("Model Insights shows the saved model comparison and threshold evaluation. Feature Intelligence shows the saved CatBoost feature-importance analysis."))
    st.warning(tr("Important note"))
    st.write(tr("CREDISENSE is a machine-learning decision-support demonstration. Predictions are estimates and should not be the sole basis for lending decisions. The app uses the saved model; it does not retrain the model during assessment."))

st.markdown(f'<div class="footer"><strong>CREDISENSE</strong><div style="font-size:14px;margin-top:7px;color:#dce7fa">{tr("Credit Card Default Risk Prediction")}</div><div style="font-size:13px;margin-top:10px;font-weight:700">{tr("Empowering Smarter Financial Futures.")}</div><small>Powered by Python · CatBoost · Streamlit</small></div>', unsafe_allow_html=True)
