import os
import html
import time
import joblib
import requests
import re
import streamlit as st

from pathlib import Path
from datetime import datetime

# ==========================================================
# TRUTHTRACE AI | INTELLIGENCE & EVIDENCE INVESTIGATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "truthtrace_tfidf_logistic.pkl"
ENV_PATH = BASE_DIR / ".env"

st.set_page_config(
    page_title="TruthTrace AI | Intelligence Lab",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# 1. ENVIRONMENT AND API CONFIGURATION
# ==========================================================

def load_env():
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(
            encoding="utf-8-sig"
        ).splitlines():
            line = line.strip()

            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = (
                    value.strip().strip('"').strip("'")
                )

load_env()

API_KEYS = [
    os.getenv("FIRECRAWL_API_KEY_1", "").strip(),
    os.getenv("FIRECRAWL_API_KEY_2", "").strip(),
    os.getenv("FIRECRAWL_API_KEY_3", "").strip()
]

API_KEYS = list(dict.fromkeys(k for k in API_KEYS if k))

# ==========================================================
# 2. LOAD MACHINE LEARNING MODEL
# ==========================================================

@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

try:
    ml_model = get_model()
    model_error = None
except Exception as exc:
    ml_model = None
    model_error = str(exc)

# ==========================================================
# 3. ANIMATED PROFESSIONAL FRONTEND
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

#MainMenu, footer, header {visibility:hidden;}

.stApp {
    background:
      radial-gradient(ellipse at 15% 5%, #193c68 0%, transparent 35%),
      radial-gradient(ellipse at 90% 10%, #3c2364 0%, transparent 35%),
      radial-gradient(ellipse at 50% 100%, #123d4c 0%, transparent 40%),
      #080e19;
    color: #eef5ff;
    font-family: 'DM Sans', sans-serif;
}

.stApp:before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: .22;
    background-image:
      radial-gradient(circle, #8bdcff 1px, transparent 1.5px);
    background-size: 55px 55px;
    animation: stars 30s linear infinite;
}

@keyframes stars {
    from {background-position: 0 0;}
    to {background-position: 220px 220px;}
}

@keyframes float {
    0%,100% {transform: translateY(0px);}
    50% {transform: translateY(-9px);}
}

@keyframes glow {
    0%,100% {box-shadow: 0 0 15px #367fd322;}
    50% {box-shadow: 0 0 35px #45c7ff55;}
}

@keyframes appear {
    from {opacity:0; transform:translateY(18px);}
    to {opacity:1; transform:translateY(0);}
}

.block-container {
    max-width: 1450px;
    padding: 2rem 3rem 4rem;
    position: relative;
    z-index: 1;
}

h1,h2,h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f3f7ff !important;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 45px;
    border-radius: 28px;
    background: linear-gradient(115deg,
       rgba(20,54,96,.97),
       rgba(54,37,93,.94),
       rgba(15,72,86,.94));
    border: 1px solid #8abaff44;
    animation: appear .8s ease, glow 5s infinite;
}

.hero:after {
    content: "✦";
    position: absolute;
    right: 8%;
    top: 10%;
    font-size: 100px;
    color: #a9eaff;
    opacity: .25;
    animation: float 4s ease-in-out infinite;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(38px,5vw,66px);
    font-weight: 800;
    letter-spacing: -2px;
    margin: 10px 0;
    background: linear-gradient(90deg,#ffffff,#92ddff,#d9c5ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.eyebrow {
    color: #9be8ff;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 800;
}

.hero-desc {
    color: #d0e0f6;
    max-width: 850px;
    line-height: 1.8;
    font-size: 15px;
}

.pill {
    display:inline-block;
    padding:8px 13px;
    margin: 12px 6px 0 0;
    border-radius:30px;
    color:#dff5ff;
    background:#ffffff13;
    border:1px solid #ffffff2b;
    font-size:10px;
    letter-spacing:1px;
}

.section-kicker {
    color:#83d8ff;
    font-size:11px;
    font-weight:800;
    letter-spacing:2.5px;
    margin-top:30px;
}

.metric {
    background:linear-gradient(145deg,#172a45,#101c30);
    border:1px solid #52739a55;
    padding:20px;
    border-radius:17px;
    min-height:105px;
    animation:appear .6s ease;
}

.metric-label {
    color:#9fb6d4;
    font-size:10px;
    letter-spacing:1.5px;
    text-transform:uppercase;
}

.metric-value {
    font-family:'Space Grotesk',sans-serif;
    color:#8ee1ff;
    font-size:27px;
    font-weight:700;
    margin-top:8px;
}

.panel {
    background:linear-gradient(145deg,#172942,#101b2d);
    border:1px solid #49658b55;
    border-radius:19px;
    padding:23px;
    margin:12px 0;
    animation:appear .6s ease;
}

.source {
    background:#14243a;
    border:1px solid #41648a66;
    border-radius:16px;
    padding:20px;
    margin:13px 0;
    animation:appear .6s ease;
}

.source a {color:#8edcff;}

.status {
    display:inline-block;
    border-radius:30px;
    padding:6px 11px;
    background:#e8a53b20;
    color:#ffd28a;
    font-size:10px;
    font-weight:800;
}

div[data-testid="stTextArea"] textarea {
    background:#101e33 !important;
    color:#f2f7ff !important;
    border:1px solid #6387b1 !important;
    border-radius:15px !important;
    font-family:'DM Sans',sans-serif !important;
    font-size:16px !important;
    padding:16px !important;
}

div[data-testid="stSelectbox"] div,
div[data-testid="stTextInput"] input {
    border-radius:10px !important;
}

div.stButton > button {
    background:linear-gradient(100deg,#267fe0,#7559dc);
    color:white;
    border:0;
    border-radius:12px;
    min-height:48px;
    font-weight:800;
    transition:all .25s ease;
}

div.stButton > button:hover {
    transform:translateY(-3px);
    box-shadow:0 8px 25px #398cdd66;
    color:white;
}

div[data-testid="stTabs"] button {
    color:#bcd5f3;
    font-weight:700;
}

hr {border-color:#49617d66;}

.footer {
    text-align:center;
    color:#839ab8;
    padding:30px;
    font-size:12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 4. HEADER
# ==========================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">INTELLIGENCE • RESEARCH • VERIFICATION</div>
    <div class="hero-title">TRUTHTRACE AI</div>
    <div style="font-size:19px;font-weight:700;color:#e7f4ff">
        Temporal Knowledge Graph for Real-Time
        Misinformation Tracking and Evidence Verification
    </div>
    <p class="hero-desc">
        An AI-powered investigation workspace for multilingual
        claim analysis, live evidence discovery, machine learning
        and human-assisted fact verification.
    </p>
    <span class="pill">TAMIL + ENGLISH</span>
    <span class="pill">LIVE WEB INTELLIGENCE</span>
    <span class="pill">MACHINE LEARNING</span>
    <span class="pill">TEMPORAL ANALYSIS</span>
    <span class="pill">HUMAN REVIEW</span>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# 5. SYSTEM HEALTH
# ==========================================================

st.markdown('<div class="section-kicker">PLATFORM HEALTH / 01</div>',
            unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

with m1:
    value = f"{len(API_KEYS)}/3"
    st.markdown(f"""
    <div class="metric">
    <div class="metric-label">Firecrawl Keys Loaded</div>
    <div class="metric-value">{value}</div>
    </div>""", unsafe_allow_html=True)

with m2:
    value = "ONLINE" if ml_model is not None else "OFFLINE"
    st.markdown(f"""
    <div class="metric">
    <div class="metric-label">ML Engine</div>
    <div class="metric-value">{value}</div>
    </div>""", unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric">
    <div class="metric-label">Initial Review Target</div>
    <div class="metric-value">10 MIN</div>
    </div>""", unsafe_allow_html=True)

with m4:
    st.markdown("""
    <div class="metric">
    <div class="metric-label">Final Decision</div>
    <div class="metric-value">HUMAN</div>
    </div>""", unsafe_allow_html=True)

# ==========================================================
# 6. FIRECRAWL SEARCH + STRICT KEYWORD / ENTITY FILTERING
# ==========================================================

STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "a", "an",
    "and", "or", "but", "in", "on", "at", "to", "from", "of", "for", "by",
    "with", "about", "that", "this", "it", "as", "into", "located", "near",
    "according", "reported", "says", "said", "claim", "claims", "இது", "அது",
    "ஒரு", "உள்ளது", "இருக்கிறது", "என்று", "மற்றும்", "ஆகிய"
}


def clean_text(value):
    value = html.unescape(str(value or ""))
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"[^\w\s'-]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip().lower()


def claim_keywords(text):
    words = re.findall(r"[a-zA-Z]{2,}|[\u0B80-\u0BFF]{2,}", text.lower())
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS and len(w) > 2))


def claim_entities(text):
    """Extract simple English proper-name phrases; this is a filter, not NER."""
    phrases = re.findall(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+){1,3}\b", text)
    cleaned = []
    for phrase in phrases:
        phrase = re.sub(r"^(The|A|An)\s+", "", phrase).strip()
        if phrase and phrase.lower() not in {p.lower() for p in cleaned}:
            cleaned.append(phrase)
    return cleaned


def make_search_query(claim, source_preference):
    entities = claim_entities(claim)
    keywords = claim_keywords(claim)
    if entities:
        # Quoted entity prevents near-name matches such as "Jai Mahal" for "Taj Mahal".
        query = '"' + entities[0] + '" ' + " ".join(keywords[:5])
    else:
        query = " ".join(keywords[:9]) or claim
    if source_preference == "News websites":
        query += " news report"
    elif source_preference == "Fact-check websites":
        query += " fact check"
    elif source_preference == "Official / Government sources":
        query += " official government"
    return query.strip()


def relevance_assessment(claim, item):
    title = str(item.get("title") or "")
    description = str(item.get("description") or "")
    markdown = str(item.get("markdown") or item.get("content") or "")
    combined = clean_text(title + " " + description + " " + markdown[:12000])
    title_text = clean_text(title)
    entities = claim_entities(claim)
    keywords = claim_keywords(claim)

    # A named English entity must appear as an exact phrase in the title or page text.
    if entities:
        # The first proper-name phrase is treated as the main subject.
        # Other place names (e.g. Jaipur) must not make an unrelated hotel relevant.
        main_entity = entities[0]
        if clean_text(main_entity) not in combined:
            return 0.0, f"Rejected: main subject '{main_entity}' not found", False
        entity_hit = len(clean_text(main_entity).split())
        title_entity = clean_text(main_entity) in title_text
        keyword_hits = sum(1 for word in keywords if word in combined)
        score = min(100.0, 45.0 + entity_hit * 12.0 + keyword_hits * 3.0 + (10 if title_entity else 0))
        return round(score, 1), "Exact entity phrase found", True

    # Tamil / mixed-language fallback: require multiple independent claim terms.
    hits = [word for word in keywords if word in combined]
    required = 2 if len(keywords) >= 2 else 1
    if len(hits) < required:
        return 0.0, "Rejected: insufficient claim-keyword overlap", False
    score = min(70.0, 20.0 + (len(hits) / max(1, len(keywords))) * 50.0)
    return round(score, 1), "Keyword overlap only; manual relevance check required", True


def live_search(claim, source_preference):
    if not API_KEYS:
        return [], "No Firecrawl API keys loaded from .env."

    query = make_search_query(claim, source_preference)
    errors = []

    for index, key in enumerate(API_KEYS, start=1):
        try:
            response = requests.post(
                "https://api.firecrawl.dev/v2/search",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json"
                },
                json={
                    "query": query,
                    "limit": 6,
                    "sources": ["web"],
                    "scrapeOptions": {"formats": ["markdown"]}
                },
                timeout=120
            )
            if not response.ok:
                errors.append(f"Key {index}: HTTP {response.status_code} - {response.text[:250]}")
                continue

            payload = response.json()
            raw_data = payload.get("data", [])
            if isinstance(raw_data, dict):
                raw_data = raw_data.get("web", []) or raw_data.get("news", [])
            if not isinstance(raw_data, list):
                raw_data = []

            accepted = []
            seen_urls = set()
            for item in raw_data:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or item.get("metadata", {}).get("sourceURL") or "")
                if not url.startswith(("https://", "http://")) or url in seen_urls:
                    continue
                seen_urls.add(url)
                score, reason, relevant = relevance_assessment(claim, item)
                item["relevance_score"] = score
                item["relevance_reason"] = reason
                item["is_relevant_candidate"] = relevant
                item["full_content_available"] = bool(str(item.get("markdown") or item.get("content") or "").strip())
                if relevant:
                    accepted.append(item)

            accepted.sort(key=lambda x: (x.get("full_content_available", False), x.get("relevance_score", 0)), reverse=True)
            return accepted, None

        except requests.RequestException as error:
            errors.append(f"Key {index}: {error}")
        except (ValueError, TypeError) as error:
            errors.append(f"Key {index}: Invalid Firecrawl response - {error}")

    return [], " | ".join(errors) if errors else "Firecrawl returned no usable results."

# ==========================================================
# 7. ML PREDICTION
# ==========================================================

def run_prediction(text):

    if ml_model is None:
        return None, None, model_error or "Model file unavailable."

    try:
        prediction = ml_model.predict([text])[0]
        confidence = None

        if hasattr(ml_model, "predict_proba"):
            probs = ml_model.predict_proba([text])[0]
            confidence = float(max(probs)) * 100

        return str(prediction), confidence, None

    except Exception as error:
        return None, None, str(error)

# ==========================================================
# 8. INVESTIGATION INPUT
# ==========================================================

st.markdown('<div class="section-kicker">INVESTIGATION WORKSPACE / 02</div>',
            unsafe_allow_html=True)

st.header("Claim Intelligence Centre")

st.write(
    "Submit a claim to initiate live source discovery and preliminary ML analysis."
)

with st.container():
    claim = st.text_area(
        "ENTER YOUR CLAIM",
        placeholder=(
            "Type or paste a news claim here...\n"
            "Example: Enter a Tamil or English news statement for investigation."
        ),
        height=145,
        key="claim_input"
    )

    c1, c2 = st.columns(2)

    with c1:
        language = st.selectbox(
            "Claim language",
            ["Auto / Mixed", "Tamil", "English"]
        )

    with c2:
        source_preference = st.selectbox(
            "Preferred evidence source",
            [
                "All available sources",
                "News websites",
                "Fact-check websites",
                "Official / Government sources"
            ]
        )

    investigate = st.button(
        "✦  INITIATE AI INVESTIGATION",
        use_container_width=True
    )

# ==========================================================
# 9. INVESTIGATION EXECUTION
# ==========================================================

if investigate:

    if not claim.strip():
        st.warning("Please enter a claim before starting.")
        st.stop()

    submitted_claim = claim.strip()
    submitted_time = datetime.now()
    start_time = time.time()

    search_query = make_search_query(submitted_claim, source_preference)

    st.markdown("---")
    st.markdown('<div class="section-kicker">LIVE PIPELINE / 03</div>',
                unsafe_allow_html=True)

    with st.status(
        "Running TruthTrace investigation pipeline...",
        expanded=True
    ) as progress:

        st.write("01 — Connecting to Firecrawl...")
        evidence, search_error = live_search(submitted_claim, source_preference)

        st.write("02 — Executing ML prediction...")
        prediction, confidence, prediction_error = run_prediction(
            submitted_claim
        )

        st.write("03 — Preparing evidence review...")
        elapsed = time.time() - start_time

        progress.update(
            label="Initial investigation completed",
            state="complete",
            expanded=False
        )

    st.session_state["last_claim"] = submitted_claim
    st.session_state["last_evidence"] = evidence
    # Search relevance is not proof of support or contradiction.
    # Keep the evidence verdict conservative until a human checks the full sources.
    st.session_state["last_evidence_verdict"] = "UNVERIFIED"
    st.session_state["last_prediction"] = prediction
    st.session_state["last_confidence"] = confidence
    st.session_state["last_time"] = submitted_time
    st.session_state["last_elapsed"] = elapsed
    st.session_state["last_search_error"] = search_error
    st.session_state["last_prediction_error"] = prediction_error

# ==========================================================
# 10. DISPLAY INVESTIGATION RESULTS
# ==========================================================

if "last_claim" in st.session_state:

    evidence = st.session_state["last_evidence"]
    prediction = st.session_state["last_prediction"]
    confidence = st.session_state["last_confidence"]
    submitted_time = st.session_state["last_time"]
    elapsed = st.session_state["last_elapsed"]

    st.markdown("---")
    st.markdown('<div class="section-kicker">INVESTIGATION RESULTS / 04</div>',
                unsafe_allow_html=True)

    st.header("Investigation Report")

    st.markdown(f"""
    <div class="panel">
    <div class="metric-label">SUBMITTED CLAIM</div>
    <h3>{html.escape(st.session_state["last_claim"])}</h3>
    <span class="status">HUMAN REVIEW PENDING</span>
    </div>
    """, unsafe_allow_html=True)

    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(f"""
        <div class="metric">
        <div class="metric-label">Sources Retrieved</div>
        <div class="metric-value">{len(evidence)}</div>
        </div>""", unsafe_allow_html=True)

    with r2:
        st.markdown(f"""
        <div class="metric">
        <div class="metric-label">Processing Time</div>
        <div class="metric-value">{elapsed:.1f}s</div>
        </div>""", unsafe_allow_html=True)

    with r3:
        st.markdown("""
        <div class="metric">
        <div class="metric-label">Review Status</div>
        <div class="metric-value" style="font-size:20px">PENDING</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
      <div class="metric-label">EVIDENCE-BASED PRELIMINARY VERDICT</div>
      <h2 style="color:#ffd28a">UNVERIFIED</h2>
      <p>Search relevance and ML confidence are not proof. A human reviewer must examine complete, reliable sources before assigning TRUE or FALSE.</p>
    </div>
    """, unsafe_allow_html=True)

    # ------------------------------------------------------
    # RESULTS TABS
    # ------------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "✦ ML Analysis",
        "◎ Live Evidence",
        "◷ Timeline",
        "◇ Human Review",
        "▤ Investigation Summary"
    ])

    # ------------------------------------------------------
    # TAB 1 - ML
    # ------------------------------------------------------

    with tab1:

        st.subheader("Machine Learning Prediction")

        if prediction is not None:

            p1, p2 = st.columns(2)

            with p1:
                st.markdown(f"""
                <div class="panel">
                <div class="metric-label">MODEL OUTPUT</div>
                <h2>{html.escape(prediction)}</h2>
                <span class="status">PRELIMINARY PREDICTION</span>
                </div>""", unsafe_allow_html=True)

            with p2:
                score = (
                    f"{confidence:.2f}%"
                    if confidence is not None else "Unavailable"
                )
                st.markdown(f"""
                <div class="panel">
                <div class="metric-label">MODEL CONFIDENCE</div>
                <h2>{score}</h2>
                <p>Model confidence is not proof of factual accuracy.</p>
                </div>""", unsafe_allow_html=True)

            st.info(
                "This model was trained on a limited labelled dataset. "
                "Its output is an experimental text classification result, "
                "not an independently verified truth verdict."
            )

        else:
            st.warning("ML model prediction is unavailable.")
            if st.session_state["last_prediction_error"]:
                st.code(st.session_state["last_prediction_error"])

    # ------------------------------------------------------
    # TAB 2 - LIVE EVIDENCE
    # ------------------------------------------------------

    with tab2:

        st.subheader("Firecrawl Live Evidence Discovery")

        if evidence:

            for i, item in enumerate(evidence, start=1):

                title = html.escape(
                    str(item.get("title") or "Untitled source")
                )

                description = html.escape(
                    str(item.get("description") or "No summary available.")
                )

                url = str(item.get("url") or "")

                published = html.escape(
                    str(
                        item.get("date")
                        or item.get("publishedDate")
                        or "Publication date unavailable"
                    )
                )

                st.markdown(f"""
                <div class="source">
                    <div class="eyebrow">EVIDENCE SOURCE {i:02d}</div>
                    <h3>{title}</h3>
                    <p style="color:#c1d2e8">{description}</p>
                    <p style="color:#92a9c6;font-size:12px">
                        Publication date: {published}
                    </p>
                    <p style="color:#92dfff;font-size:12px">
                        Relevance indicator: {float(item.get("relevance_score", 0)):.1f}% — {html.escape(str(item.get("relevance_reason", "Needs review")))}
                    </p>
                    <span class="status">{"FULL CONTENT RETRIEVED" if item.get("full_content_available") else "SNIPPET ONLY — REVIEW REQUIRED"}</span>
                </div>
                """, unsafe_allow_html=True)

                page_text = str(item.get("markdown") or item.get("content") or "").strip()
                if page_text:
                    with st.expander(f"Read retrieved content — Source {i}"):
                        st.write(page_text[:12000])
                else:
                    st.caption("Full page content was not returned by Firecrawl. This source cannot support an automated factual verdict.")

                if url.startswith(("https://", "http://")):
                    st.markdown(f"[↗ Open original source]({url})")

        else:
            st.warning("No sources were returned by Firecrawl.")

            if st.session_state["last_search_error"]:
                st.error("Search request failed:")
                st.code(st.session_state["last_search_error"])

        st.caption(
            "Retrieved sources are evidence candidates. Their relevance, "
            "credibility and agreement with the claim must be checked."
        )

    # ------------------------------------------------------
    # TAB 3 - TEMPORAL TIMELINE
    # ------------------------------------------------------

    with tab3:

        st.subheader("Temporal Investigation Timeline")

        st.markdown(f"""
        <div class="panel">
        <p>● Claim submitted</p>
        <p style="color:#8fa9c9">{submitted_time.strftime("%d %b %Y — %H:%M:%S")}</p>
        <hr>
        <p>● Firecrawl evidence discovery</p>
        <p style="color:#8fa9c9">{"Sources retrieved: " + str(len(evidence)) if evidence else "No sources retrieved"}</p>
        <hr>
        <p>● ML prediction</p>
        <p style="color:#8fa9c9">{html.escape(prediction) if prediction is not None else "Unavailable"}</p>
        <hr>
        <p>◉ Human verification</p>
        <p style="color:#ffd28a">Pending</p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "The 10-minute review is the proposed initial review target "
            "in the project workflow. It is not a guaranteed verification SLA."
        )

    # ------------------------------------------------------
    # TAB 4 - HUMAN REVIEW
    # ------------------------------------------------------

    with tab4:

        st.subheader("Human Verification Desk")

        st.warning(
            "Only an authorised human reviewer should assign a final "
            "Verified True or Verified False decision after examining "
            "the original evidence."
        )

        review_status = st.selectbox(
            "Reviewer decision",
            [
                "Pending Review",
                "Under Investigation",
                "Verified True",
                "Verified False",
                "Inconclusive"
            ],
            key="review_choice"
        )

        reviewer = st.text_input(
            "Reviewer name / ID (optional)",
            key="reviewer_name"
        )

        notes = st.text_area(
            "Evidence reasoning and review notes",
            height=120,
            key="review_notes"
        )

        if st.button("SAVE HUMAN REVIEW"):

            st.session_state["saved_review"] = {
                "claim": st.session_state["last_claim"],
                "status": review_status,
                "reviewer": reviewer,
                "notes": notes,
                "saved_at": datetime.now().isoformat()
            }

            st.success(
                "Review saved in the current application session."
            )

        if "saved_review" in st.session_state:
            st.write("Current session review:")
            st.json(st.session_state["saved_review"])

    # ------------------------------------------------------
    # TAB 5 - SUMMARY
    # ------------------------------------------------------

    with tab5:

        st.subheader("Investigation Summary")

        summary = {
            "claim": st.session_state["last_claim"],
            "submission_time": submitted_time.isoformat(),
            "relevant_evidence_candidates": len(evidence),
            "evidence_verdict": "UNVERIFIED",
            "search_query": make_search_query(st.session_state["last_claim"], "All available sources"),
            "ml_prediction": prediction,
            "ml_confidence": confidence,
            "human_review": "Pending",
            "processing_seconds": round(elapsed, 2)
        }

        st.json(summary)

        st.download_button(
            "⬇ Download Investigation Summary",
            data=__import__("json").dumps(
                summary,
                indent=4,
                ensure_ascii=False
            ),
            file_name="TruthTrace_Investigation_Report.json",
            mime="application/json"
        )

# ==========================================================
# 11. PLATFORM CAPABILITIES
# ==========================================================

st.markdown("---")
st.markdown('<div class="section-kicker">PLATFORM ARCHITECTURE / 05</div>',
            unsafe_allow_html=True)

st.header("Intelligence Modules")

cards = [
    ("01", "Claim Intelligence", "Multilingual claim submission and investigation."),
    ("02", "Live Evidence Discovery", "On-demand Firecrawl web source retrieval."),
    ("03", "ML Prediction Engine", "Experimental TF-IDF and Logistic Regression analysis."),
    ("04", "Temporal Investigation", "Claim submission and investigation event timeline."),
    ("05", "Human Verification", "Reviewer-assisted final decision workflow."),
    ("06", "Research Reporting", "Downloadable investigation summary.")
]

for start in range(0, len(cards), 3):

    cols = st.columns(3)

    for col, card in zip(cols, cards[start:start+3]):
        with col:
            st.markdown(f"""
            <div class="panel">
                <div class="eyebrow">MODULE {card[0]}</div>
                <h3>{card[1]}</h3>
                <p style="color:#a9bfdc">{card[2]}</p>
            </div>
            """, unsafe_allow_html=True)

# ==========================================================
# 12. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    <b>TRUTHTRACE AI — RESEARCH PROTOTYPE</b><br>
    Temporal Knowledge Graph for Real-Time Misinformation
    Tracking and Evidence Verification<br><br>
    AI-assisted investigation • Evidence discovery • Human accountability
</div>
""", unsafe_allow_html=True)
