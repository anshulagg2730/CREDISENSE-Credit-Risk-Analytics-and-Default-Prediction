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

# Optional Hindi interface. This only translates visible UI text; model inputs,
# feature names, preprocessing, threshold and prediction logic remain unchanged.
HI_TEXT = {
    "CREDIT RISK ANALYTICS PLATFORM": "क्रेडिट जोखिम विश्लेषण प्लेटफ़ॉर्म",
    "Understand risk. Make smarter decisions.": "जोखिम समझें। बेहतर निर्णय लें।",
    "A machine-learning powered workspace to assess credit card default risk, explore model performance and understand the signals behind predictions.": "क्रेडिट कार्ड डिफ़ॉल्ट जोखिम का आकलन करने, मॉडल प्रदर्शन समझने और भविष्यवाणियों के संकेत जानने के लिए मशीन लर्निंग आधारित प्लेटफ़ॉर्म।",
    "Selected model": "चुना गया मॉडल", "Trained classification pipeline": "प्रशिक्षित वर्गीकरण मॉडल",
    "Decision threshold": "निर्णय सीमा", "Saved configuration": "सहेजी गई सेटिंग",
    "Input variables": "इनपुट फ़ीचर्स", "Original + engineered features": "मूल और तैयार किए गए फ़ीचर्स",
    "Prediction type": "भविष्यवाणी का प्रकार", "Default / No default": "डिफ़ॉल्ट / नॉन-डिफ़ॉल्ट",
    "Explore your workspace": "अपने कार्यक्षेत्र को देखें",
    "Customer Assessment": "ग्राहक मूल्यांकन", "Model Insights": "मॉडल विश्लेषण",
    "Feature Intelligence": "फ़ीचर विश्लेषण", "Prediction Engine": "भविष्यवाणी इंजन",
    "Enter customer details, repayment history and account amounts to generate a risk assessment.": "जोखिम आकलन के लिए ग्राहक की जानकारी, भुगतान इतिहास और खाते की राशि दर्ज करें।",
    "Review the saved model comparison and threshold evaluation results.": "मॉडल तुलना और निर्णय सीमा के परिणाम देखें।",
    "Explore feature importance values from the trained model.": "प्रशिक्षित मॉडल के महत्वपूर्ण फ़ीचर्स देखें।",
    "The saved CatBoost pipeline is loaded and ready to evaluate customer inputs.": "CatBoost मॉडल लोड है और ग्राहक जानकारी का आकलन करने के लिए तैयार है।",
    "Open Customer Assessment →": "ग्राहक मूल्यांकन खोलें →", "Open Model Insights →": "मॉडल विश्लेषण खोलें →",
    "Open Feature Intelligence →": "फ़ीचर विश्लेषण खोलें →", "Go to Customer Assessment →": "ग्राहक मूल्यांकन पर जाएँ →",
    "Decision-support demonstration: predictions are model estimates and should not be the sole basis for lending decisions.": "यह निर्णय-सहायता हेतु प्रदर्शन है। भविष्यवाणियाँ मॉडल के अनुमान हैं; ऋण संबंधी निर्णय केवल इनके आधार पर न लें।",
    "← Back to Overview": "← मुख्य पृष्ठ पर लौटें",
    "INDIVIDUAL CUSTOMER WORKFLOW": "व्यक्तिगत ग्राहक प्रक्रिया",
    "Customer risk assessment": "ग्राहक जोखिम आकलन",
    "Enter the customer profile, repayment history and account amounts. The saved model pipeline calculates the prediction.": "ग्राहक की जानकारी, भुगतान इतिहास और खाते की राशि दर्ज करें। सहेजा गया मॉडल जोखिम का अनुमान लगाएगा।",
    "01 · Customer profile": "01 · ग्राहक की जानकारी", "Credit limit (LIMIT_BAL)": "क्रेडिट सीमा (LIMIT_BAL)",
    "Sex": "लिंग", "Male (1)": "पुरुष (1)", "Female (2)": "महिला (2)",
    "Education": "शिक्षा", "Marriage": "वैवाहिक स्थिति", "Age": "आयु",
    "02 · Repayment status": "02 · भुगतान स्थिति", "03 · Billing amounts": "03 · बिल राशि",
    "04 · Previous payments": "04 · पिछले भुगतान", "⚡  Calculate customer risk": "⚡  ग्राहक जोखिम का आकलन करें",
    "Assessment result": "आकलन का परिणाम", "CUSTOMER RISK CATEGORY": "ग्राहक जोखिम श्रेणी",
    "LOW": "कम", "MEDIUM": "मध्यम", "HIGH": "उच्च", "RISK": "जोखिम",
    "Estimated default probability": "डिफ़ॉल्ट होने की अनुमानित संभावना",
    "Default probability": "डिफ़ॉल्ट संभावना", "Model probability for class 1": "क्लास 1 की मॉडल संभावना",
    "Predicted class": "अनुमानित क्लास", "1 = Default · 0 = No default": "1 = डिफ़ॉल्ट · 0 = नॉन-डिफ़ॉल्ट",
    "Classification rule: class 1 when probability ≥ {threshold:.2f}; otherwise class 0.": "वर्गीकरण नियम: संभावना ≥ {threshold:.2f} होने पर क्लास 1, अन्यथा क्लास 0।",
    "The model classifies this input as default at the configured threshold.": "निर्धारित सीमा के अनुसार मॉडल इस ग्राहक को डिफ़ॉल्ट श्रेणी में रखता है।",
    "The model classifies this input as non-default at the configured threshold.": "निर्धारित सीमा के अनुसार मॉडल इस ग्राहक को नॉन-डिफ़ॉल्ट श्रेणी में रखता है।",
    "⬇️ Download assessment data (CSV)": "⬇️ आकलन डेटा डाउनलोड करें (CSV)",
    "MODEL PERFORMANCE WORKSPACE": "मॉडल प्रदर्शन कार्यक्षेत्र", "Model insights": "मॉडल विश्लेषण",
    "Explore the saved model comparison and threshold evaluation results from your project analysis.": "अपने प्रोजेक्ट के मॉडल तुलना और निर्णय सीमा के परिणाम देखें।",
    "Model comparison": "मॉडल तुलना", "Compare models using": "इस मापदंड से मॉडल की तुलना करें",
    "Threshold evaluation": "निर्णय सीमा मूल्यांकन",
    "advanced_model_comparison.csv was not found or contains no rows.": "advanced_model_comparison.csv फ़ाइल नहीं मिली या उसमें डेटा नहीं है।",
    "optimized_threshold_comparison.csv was not found or contains no rows.": "optimized_threshold_comparison.csv फ़ाइल नहीं मिली या उसमें डेटा नहीं है।",
    "Selected threshold is read from catboost_config.json: {threshold:.2f}. This app does not retrain the model.": "चुनी गई निर्णय सीमा catboost_config.json से ली गई है: {threshold:.2f}। यह ऐप मॉडल को दोबारा प्रशिक्षित नहीं करता।",
    "MODEL EXPLAINABILITY WORKSPACE": "मॉडल व्याख्या कार्यक्षेत्र", "Feature intelligence": "फ़ीचर विश्लेषण",
    "Explore the saved feature-importance analysis to understand which variables contributed most to the trained model.": "फ़ीचर महत्व विश्लेषण से जानें कि किन variables का मॉडल के अनुमान में अधिक योगदान है।",
    "catboost_feature_importance.csv was not found or contains no rows.": "catboost_feature_importance.csv फ़ाइल नहीं मिली या उसमें डेटा नहीं है।",
    "The feature-importance CSV must contain Feature and Importance columns.": "फ़ीचर महत्व CSV में Feature और Importance कॉलम होने चाहिए।",
    "Number of features to display": "दिखाए जाने वाले फ़ीचर्स की संख्या", "Available features": "उपलब्ध फ़ीचर्स",
    "Saved CatBoost importance file": "सहेजी गई CatBoost फ़ाइल", "Top feature": "सबसे महत्वपूर्ण फ़ीचर",
    "View complete feature-importance table": "फ़ीचर महत्व की पूरी तालिका देखें",
    "⬇️ Download feature importance (CSV)": "⬇️ फ़ीचर महत्व डाउनलोड करें (CSV)",
    "Credit Card Default Risk Prediction": "क्रेडिट कार्ड डिफ़ॉल्ट जोखिम अनुमान",
    "Empowering Smarter Financial Futures.": "बेहतर वित्तीय निर्णयों की ओर।",
    "Powered by Python · CatBoost · Streamlit": "Python · CatBoost · Streamlit द्वारा संचालित",
    "WORKSPACE": "कार्य क्षेत्र", "Language / भाषा": "भाषा / Language",
    "Overview": "मुख्य पृष्ठ", "CATBOOST MODEL LOADED": "CATBOOST मॉडल लोड है",
    "QUICK ACTIONS": "त्वरित विकल्प", "Model Performance": "मॉडल प्रदर्शन",
    "Project Documentation": "प्रोजेक्ट दस्तावेज़", "Share App Link": "ऐप लिंक साझा करें",
    "About & Future Roadmap": "परिचय और भविष्य की योजना",
    "CREDISENSE is a credit-risk decision-support demonstration powered by a saved CatBoost pipeline.": "CREDISENSE, सहेजे गए CatBoost मॉडल पर आधारित क्रेडिट जोखिम निर्णय-सहायता प्लेटफ़ॉर्म है।",
    "Planned enhancements": "आगामी सुधार", "Batch customer assessment": "एक साथ कई ग्राहकों का मूल्यांकन",
    "Downloadable PDF reports": "डाउनलोड करने योग्य PDF रिपोर्ट", "Explainable AI insights": "Explainable AI विश्लेषण",
}

def tx(value):
    if not isinstance(value, str) or st.session_state.get("ui_language", "English") != "हिन्दी":
        return value
    # Translate both complete labels and phrases embedded in HTML/f-strings.
    for english in sorted(HI_TEXT, key=len, reverse=True):
        value = value.replace(english, HI_TEXT[english])
    return value

# Translate user-facing Streamlit labels/messages without changing data/model code.
for _method in ("markdown", "caption", "info", "warning", "success", "error",
                "button", "form_submit_button", "download_button", "number_input",
                "selectbox", "slider", "expander"):
    _original = getattr(st, _method)
    def _make_translator(original):
        def _translated(*args, **kwargs):
            args = tuple(tx(v) if isinstance(v, str) else v for v in args)
            kwargs = {k: (tx(v) if isinstance(v, str) else v) for k, v in kwargs.items()}
            return original(*args, **kwargs)
        return _translated
    setattr(st, _method, _make_translator(_original))

_original_radio = st.radio
def _translated_radio(label, options, *args, **kwargs):
    if label == "WORKSPACE":
        # Keep original option values in session state; only display Hindi labels.
        kwargs["format_func"] = tx
    return _original_radio(tx(label), options, *args, **kwargs)
st.radio = _translated_radio

# Translate labels returned by format_func (e.g. Male/Female) while preserving values.
_original_selectbox = st.selectbox
def _translated_selectbox(label, options, *args, **kwargs):
    if "format_func" in kwargs and kwargs["format_func"] is not None:
        original_format = kwargs["format_func"]
        kwargs["format_func"] = lambda value: tx(original_format(value))
    return _original_selectbox(tx(label), options, *args, **kwargs)
st.selectbox = _translated_selectbox

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--navy:#0b1730;--cyan:#24c6dc;--line:#e5ebf4}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(180deg,#f7faff,#f1f6fc);color:#14233d}
[data-testid="stHeader"]{height:3rem;min-height:3rem;background:transparent}
[data-testid="stToolbar"]{visibility:visible}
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

/* Restore CREDISENSE's original light-blue / white control palette. */
.stApp, [data-testid="stAppViewContainer"]{color:#14233d!important}
[data-testid="stWidgetLabel"] p,
.stSelectbox label, .stNumberInput label, .stSlider label,
.stRadio label, .stTextInput label{color:#536783!important;font-weight:600!important}
[data-baseweb="select"] > div{
    background:#ffffff!important;color:#142642!important;
    border:1px solid #d8e4f2!important;border-radius:10px!important;
    box-shadow:0 2px 8px #1730530a!important;
}
[data-baseweb="select"] input{color:#142642!important}
[data-baseweb="select"] span{color:#142642!important}
[data-baseweb="popover"] [role="listbox"]{
    background:#ffffff!important;border:1px solid #d8e4f2!important;
    box-shadow:0 10px 28px #17305320!important;
}
[data-baseweb="popover"] [role="option"]{color:#142642!important;background:#ffffff!important}
[data-baseweb="popover"] [role="option"]:hover{background:#eaf5ff!important}
[data-baseweb="input"] > div, [data-baseweb="input"] input,
.stNumberInput input, .stTextInput input{
    background:#ffffff!important;color:#142642!important;
    border-color:#d8e4f2!important;border-radius:10px!important;
}
[data-testid="stForm"] [data-baseweb="select"] > div,
[data-testid="stForm"] [data-baseweb="input"] > div{
    background:#ffffff!important;color:#142642!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div{
    background:#f5faff!important;border:1px solid #8bcfe0!important;
    color:#142642!important;box-shadow:0 3px 12px #00152d22!important;
}
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] input{color:#142642!important}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#d8e9fb!important}
[data-testid="stSlider"] [role="slider"]{background:#16a6c1!important;border-color:#16a6c1!important}
[data-testid="stProgressBar"] > div > div{background:linear-gradient(90deg,#1765c8,#24c6dc)!important}

/* Force the original light CREDISENSE controls, including BaseWeb inner layers. */
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div,
div[data-baseweb="input"] > div,
div[data-baseweb="input"] > div > div,
div[data-baseweb="textarea"] > div{
    background:#ffffff!important;
    color:#142642!important;
    border-color:#cddded!important;
    border-radius:10px!important;
}
div[data-baseweb="select"] [data-testid="stMarkdownContainer"],
div[data-baseweb="select"] span,
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea{
    color:#142642!important;
    -webkit-text-fill-color:#142642!important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] > div,
[data-testid="stSidebar"] div[data-baseweb="select"] > div > div{
    background:#f5faff!important;
    color:#142642!important;
    border-color:#8bcfe0!important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] span,
[data-testid="stSidebar"] div[data-baseweb="select"] input{
    color:#142642!important;
    -webkit-text-fill-color:#142642!important;
}
[data-baseweb="popover"] [role="option"]{color:#142642!important;background:#ffffff!important}
[data-baseweb="popover"] [role="option"]:hover{background:#eaf5ff!important}

/* Streamlit Cloud toolbar is platform-owned. Keep its three-dot menu only;
   provide CREDISENSE-specific actions inside the app sidebar instead. */
header [data-testid="stToolbar"] [data-testid="stToolbarActions"] > div:not(:last-child){display:none!important}
header [data-testid="stToolbar"] button[title*="GitHub"],
header [data-testid="stToolbar"] button[aria-label*="GitHub"],
header [data-testid="stToolbar"] button[title*="Edit"],
header [data-testid="stToolbar"] button[aria-label*="Edit"]{display:none!important}
.quick-action-note{font-size:11px;color:#a9bdd8;line-height:1.45;margin-top:4px}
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

def navigate_to(target_page):
    # Streamlit callbacks run before the script reruns, so the radio state
    # can safely be updated here.
    st.session_state["page_nav"] = target_page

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
    st.selectbox("Language / भाषा", ["English", "हिन्दी"], key="ui_language")
    st.caption("Credit Card Default Risk Prediction")
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Overview", "Customer Assessment", "Model Insights", "Feature Intelligence"], key="page_nav")
    st.markdown("---")
    st.caption("Empowering Smarter Financial Futures.")
    st.caption("Python · CatBoost · Streamlit")
    st.markdown("---")
    st.markdown(f"**{tx('QUICK ACTIONS')}**")
    st.button(
        tx("Model Performance"), key="quick_model_performance", use_container_width=True,
        on_click=navigate_to, args=("Model Insights",)
    )
    st.link_button(
        tx("Project Documentation"),
        "https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction#readme",
        use_container_width=True
    )
    with st.expander(tx("Share App Link")):
        st.code("https://credisense-credit-risk.streamlit.app/", language=None)
    with st.expander(tx("About & Future Roadmap")):
        st.caption(tx("CREDISENSE is a credit-risk decision-support demonstration powered by a saved CatBoost pipeline."))
        st.markdown("**" + tx("Planned enhancements") + "**")
        st.caption("• " + tx("Batch customer assessment"))
        st.caption("• " + tx("Downloadable PDF reports"))
        st.caption("• " + tx("Explainable AI insights"))

# Persistent in-page navigation: every inner page gets a clear way home.
if page != "Overview":
    back_col, spacer_col = st.columns([1, 7])
    with back_col:
        st.button(
            "← Back to Overview",
            key="back_to_overview",
            on_click=navigate_to,
            args=("Overview",),
            use_container_width=True,
        )

if page == "Overview":
    hero("CREDIT RISK ANALYTICS PLATFORM", "Understand risk. Make smarter decisions.", "A machine-learning powered workspace to assess credit card default risk, explore model performance and understand the signals behind predictions.")
    a,b,c,d = st.columns(4)
    with a: metric("Selected model", "CatBoost", "Trained classification pipeline")
    with b: metric("Decision threshold", f"{threshold:.2f}", "Saved configuration")
    with c: metric("Input variables", "30", "Original + engineered features")
    with d: metric("Prediction type", "Binary", "Default / No default")
    st.markdown('<div class="section">Explore your workspace</div>', unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        st.markdown('<div class="tile">🧾<h4>Customer Assessment</h4><p>Enter customer details, repayment history and account amounts to generate a risk assessment.</p></div>', unsafe_allow_html=True)
        st.button("Open Customer Assessment →", key="go_assessment", use_container_width=True,
                  on_click=navigate_to, args=("Customer Assessment",))
        st.markdown('<div class="tile">📊<h4>Model Insights</h4><p>Review the saved model comparison and threshold evaluation results.</p></div>', unsafe_allow_html=True)
        st.button("Open Model Insights →", key="go_insights", use_container_width=True,
                  on_click=navigate_to, args=("Model Insights",))
    with y:
        st.markdown('<div class="tile">🧠<h4>Feature Intelligence</h4><p>Explore feature importance values from the trained model.</p></div>', unsafe_allow_html=True)
        st.button("Open Feature Intelligence →", key="go_features", use_container_width=True,
                  on_click=navigate_to, args=("Feature Intelligence",))
        st.markdown('<div class="tile">⚡<h4>Prediction Engine</h4><p>The saved CatBoost pipeline is loaded and ready to evaluate customer inputs.</p></div>', unsafe_allow_html=True)
        st.button("Go to Customer Assessment →", key="go_prediction", use_container_width=True,
                  on_click=navigate_to, args=("Customer Assessment",))
    st.info("Decision-support demonstration: predictions are model estimates and should not be the sole basis for lending decisions.")

elif page == "Customer Assessment":
    hero("INDIVIDUAL CUSTOMER WORKFLOW", "Customer risk assessment", "Enter the customer profile, repayment history and account amounts. The saved model pipeline calculates the prediction.")
    with st.form("customer_form"):
        st.markdown("#### 01 · Customer profile")
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: limit_bal = st.number_input("Credit limit (LIMIT_BAL)", min_value=0, value=50000, step=5000)
        with c2: sex = st.selectbox("Sex", [1,2], format_func=lambda x: "Male (1)" if x==1 else "Female (2)")
        with c3: education = st.selectbox("Education", [1,2,3,4,5,6], index=1)
        with c4: marriage = st.selectbox("Marriage", [1,2,3])
        with c5: age = st.number_input("Age", min_value=18, max_value=100, value=30)
        st.markdown("---")
        st.markdown("#### 02 · Repayment status")
        pay_names = ["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]
        pay_values = {}
        cols = st.columns(6)
        for col,name in zip(cols,pay_names):
            with col:
                pay_values[name] = st.selectbox(name, list(range(-2,10)), index=2, key=f"p_{name}")
        st.markdown("---")
        st.markdown("#### 03 · Billing amounts")
        bill_values = {}
        cols = st.columns(3)
        for i,col in enumerate(cols,1):
            with col:
                bill_values[f"BILL_AMT{i}"] = st.number_input(f"BILL_AMT{i}", value=0, step=1000, key=f"b_{i}")
                bill_values[f"BILL_AMT{i+3}"] = st.number_input(f"BILL_AMT{i+3}", value=0, step=1000, key=f"b_{i+3}")
        st.markdown("---")
        st.markdown("#### 04 · Previous payments")
        payment_values = {}
        cols = st.columns(3)
        for i,col in enumerate(cols,1):
            with col:
                payment_values[f"PAY_AMT{i}"] = st.number_input(f"PAY_AMT{i}", value=0, step=1000, key=f"pm_{i}")
                payment_values[f"PAY_AMT{i+3}"] = st.number_input(f"PAY_AMT{i+3}", value=0, step=1000, key=f"pm_{i+3}")
        submitted = st.form_submit_button("⚡  Calculate customer risk", use_container_width=True)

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
        st.markdown('<div class="section">Assessment result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result {css}"><div style="font-size:11px;letter-spacing:2px;font-weight:800">CUSTOMER RISK CATEGORY</div><div style="font-size:34px;font-weight:800;margin:6px 0">{risk} RISK</div><div>Estimated default probability: {probability:.2%}</div></div>', unsafe_allow_html=True)
        r1,r2,r3 = st.columns(3)
        with r1: metric("Default probability", f"{probability:.2%}", "Model probability for class 1")
        with r2: metric("Predicted class", str(prediction), "1 = Default · 0 = No default")
        with r3: metric("Decision threshold", f"{threshold:.2f}", "Saved configuration")
        st.progress(min(max(probability,0.0),1.0), text="Estimated default probability")
        st.caption(f"Classification rule: class 1 when probability ≥ {threshold:.2f}; otherwise class 0.")
        if prediction == 1: st.warning("The model classifies this input as default at the configured threshold.")
        else: st.success("The model classifies this input as non-default at the configured threshold.")
        st.download_button("⬇️ Download assessment data (CSV)", pd.DataFrame([customer_data]).to_csv(index=False).encode("utf-8"), "credisense_customer_assessment.csv", "text/csv")

elif page == "Model Insights":
    hero("MODEL PERFORMANCE WORKSPACE", "Model insights", "Explore the saved model comparison and threshold evaluation results from your project analysis.")
    comparison = load_csv("advanced_model_comparison.csv")
    threshold_data = load_csv("optimized_threshold_comparison.csv")
    if comparison is not None and not comparison.empty:
        st.markdown('<div class="section">Model comparison</div>', unsafe_allow_html=True)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        metrics = [c for c in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"] if c in comparison.columns]
        if metrics:
            selected = st.selectbox("Compare models using", metrics)
            if "Model" in comparison.columns:
                fig = px.bar(comparison, x="Model", y=selected, color="Model", text_auto=".3f", title=f"{selected} by model")
                fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(family="DM Sans"), margin=dict(l=15,r=15,t=55,b=15))
                fig.update_yaxes(range=[0,1], gridcolor="#edf1f7")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("advanced_model_comparison.csv was not found or contains no rows.")
    st.markdown('<div class="section">Threshold evaluation</div>', unsafe_allow_html=True)
    if threshold_data is not None and not threshold_data.empty:
        st.dataframe(threshold_data, use_container_width=True, hide_index=True)
    else:
        st.info("optimized_threshold_comparison.csv was not found or contains no rows.")
    st.caption(f"Selected threshold is read from catboost_config.json: {threshold:.2f}. This app does not retrain the model.")

elif page == "Feature Intelligence":
    hero("MODEL EXPLAINABILITY WORKSPACE", "Feature intelligence", "Explore the saved feature-importance analysis to understand which variables contributed most to the trained model.")
    importance = load_csv("catboost_feature_importance.csv")
    if importance is None or importance.empty:
        st.warning("catboost_feature_importance.csv was not found or contains no rows.")
    elif not {"Feature","Importance"}.issubset(importance.columns):
        st.error("The feature-importance CSV must contain Feature and Importance columns.")
    else:
        importance = importance.copy()
        importance["Importance"] = pd.to_numeric(importance["Importance"], errors="coerce")
        importance = importance.dropna(subset=["Importance"]).sort_values("Importance", ascending=False)
        if not importance.empty:
            max_items = min(30,len(importance))
            count = st.slider("Number of features to display", 5, max(5,max_items), min(15,max_items))
            top = importance.head(count).sort_values("Importance",ascending=True)
            a,b = st.columns(2)
            with a: metric("Available features",str(len(importance)),"Saved CatBoost importance file")
            with b: metric("Top feature",str(importance.iloc[0]["Feature"]),f"Importance: {importance.iloc[0]['Importance']:.4f}")
            fig = px.bar(top,x="Importance",y="Feature",orientation="h",text_auto=".4f",title=f"Top {count} feature importance")
            fig.update_layout(plot_bgcolor="white",paper_bgcolor="white",font=dict(family="DM Sans"),margin=dict(l=15,r=20,t=55,b=15),yaxis_title="")
            fig.update_xaxes(gridcolor="#edf1f7")
            st.plotly_chart(fig,use_container_width=True)
            with st.expander("View complete feature-importance table"):
                st.dataframe(importance,use_container_width=True,hide_index=True)
            st.download_button("⬇️ Download feature importance (CSV)",importance.to_csv(index=False).encode("utf-8"),"credisense_feature_importance.csv","text/csv")

st.markdown('<div class="footer"><strong>CREDISENSE</strong><div style="font-size:14px;margin-top:7px;color:#dce7fa">Credit Card Default Risk Prediction</div><div style="font-size:13px;margin-top:10px;font-weight:700">Empowering Smarter Financial Futures.</div><small>Powered by Python · CatBoost · Streamlit</small></div>', unsafe_allow_html=True)
