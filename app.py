

import re
import numpy as np
import pandas as pd
import joblib
import torch
import gradio as gr

from transformers import RobertaTokenizer, RobertaForSequenceClassification
from peft import PeftModel

# =======================================================================
# Configuration
# =======================================================================

LABEL_NAMES = ["Bearish", "Neutral", "Bullish"]
MODELS_DIR  = "./"

SENTIMENT_COLORS = {
    "Bullish": {"bg": "#dcfce7", "border": "#16a34a", "text": "#14532d", "badge": "#16a34a"},
    "Bearish": {"bg": "#fee2e2", "border": "#dc2626", "text": "#7f1d1d", "badge": "#dc2626"},
    "Neutral": {"bg": "#f1f5f9", "border": "#475569", "text": "#1e293b", "badge": "#475569"},
}

# =======================================================================
# Load Models
# =======================================================================

print("Loading classical models...")
nb_model_inf = joblib.load(f"{MODELS_DIR}nb_model.joblib")
lr_model_inf = joblib.load(f"{MODELS_DIR}lr_model.joblib")
print("  Naive Bayes loaded")
print("  Logistic Regression loaded")

print("Loading RoBERTa + LoRA...")
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_base   = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=3)
rob_inf = PeftModel.from_pretrained(_base, f"{MODELS_DIR}roberta_lora_saved").to(device)
rob_inf.eval()
rob_tok = RobertaTokenizer.from_pretrained(f"{MODELS_DIR}roberta_lora_saved")
print(f"  RoBERTa loaded on: {device}")
print("All models ready.\n")

# =======================================================================
# Ticker Extractor
# =======================================================================

try:
    SP500_URL  = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    TICKER_SET = set(pd.read_csv(SP500_URL)["Symbol"].str.upper())
    print(f"Loaded {len(TICKER_SET)} S&P 500 tickers.")
except Exception:
    TICKER_SET = {
        "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "TSLA",
        "JPM",  "JNJ",  "V",     "PG",   "MA",   "HD",   "CVX",  "MRK",
        "ABBV", "COST", "PEP",   "WMT",  "BAC",  "KO",   "MCD",  "NFLX",
        "AMD",  "INTC", "IBM",   "GS",   "QCOM", "SBUX", "ORCL", "CRM",
        "BA",   "GE",   "CAT",   "XOM",  "WFC",  "MS",   "UPS",  "AMGN",
        "CSCO", "ACN",  "ABT",   "LLY",  "ADBE", "TMO",  "DHR",  "NEE",
    }
    print("Using fallback ticker list.")


def extract_tickers(text: str) -> list:
    found = set()

    # --- Pass 1: match explicit ticker symbols ($AAPL or plain AAPL) ---
    pattern = r"\$([A-Z]{1,5})\b|\b([A-Z]{1,5})\b"
    for m in re.findall(pattern, text):
        t = m[0] or m[1]
        if t in TICKER_SET:
            found.add(t)

    # --- Pass 2: match common company names and resolve to ticker ---
    COMPANY_MAP = {
        "Apple":        "AAPL",  "Microsoft":   "MSFT",  "Google":      "GOOGL",
        "Alphabet":     "GOOGL", "Amazon":      "AMZN",  "NVIDIA":      "NVDA",
        "Nvidia":       "NVDA",  "Meta":        "META",  "Tesla":       "TSLA",
        "Netflix":      "NFLX",  "AMD":         "AMD",   "Intel":       "INTC",
        "IBM":          "IBM",   "Qualcomm":    "QCOM",  "Oracle":      "ORCL",
        "Salesforce":   "CRM",   "Adobe":       "ADBE",  "Starbucks":   "SBUX",
        "Walmart":      "WMT",   "Costco":      "COST",  "Coca-Cola":   "KO",
        "Coke":         "KO",    "McDonald":    "MCD",   "JPMorgan":    "JPM",
        "Goldman":      "GS",    "Goldman Sachs":"GS",   "Morgan Stanley":"MS",
        "Bank of America":"BAC", "Wells Fargo": "WFC",   "ExxonMobil":  "XOM",
        "Exxon":        "XOM",   "Chevron":     "CVX",   "Boeing":      "BA",
        "Caterpillar":  "CAT",   "UPS":         "UPS",   "Home Depot":  "HD",
        "Pfizer":       "PFE",   "Johnson":     "JNJ",   "AbbVie":      "ABBV",
        "Merck":        "MRK",   "Amgen":       "AMGN",  "Abbott":      "ABT",
        "Broadcom":     "AVGO",  "Visa":        "V",     "Mastercard":  "MA",
        "PayPal":       "PYPL",  "Uber":        "UBER",  "Airbnb":      "ABNB",
        "Spotify":      "SPOT",  "Shopify":     "SHOP",  "Palantir":    "PLTR",
        "OpenAI":       None,    "Fed":         None,    "OPEC":        None,
    }

    for name, ticker in COMPANY_MAP.items():
        if ticker and re.search(rf'\b{re.escape(name)}\b', text, re.IGNORECASE):
            found.add(ticker)

    return sorted(found)



CALIBRATION_WEIGHTS = np.array([1.4, 0.6, 1.2])  # [Bearish, Neutral, Bullish]


def _predict_classical(text: str, model):
    proba = model.predict_proba([text])[0]
    proba = proba * CALIBRATION_WEIGHTS
    proba = proba / proba.sum()
    idx   = int(np.argmax(proba))
    return LABEL_NAMES[idx], float(proba[idx])


def _predict_roberta(text: str):
    inputs = rob_tok(
        text, return_tensors="pt", truncation=True,
        max_length=128, padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = rob_inf(**inputs).logits
    proba = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    proba = proba * CALIBRATION_WEIGHTS
    proba = proba / proba.sum()
    idx   = int(np.argmax(proba))
    return LABEL_NAMES[idx], float(proba[idx])


MODEL_MAP = {
    "Naive Bayes (TF-IDF)":         lambda t: _predict_classical(t, nb_model_inf),
    "Logistic Regression (TF-IDF)": lambda t: _predict_classical(t, lr_model_inf),
    "RoBERTa + LoRA":               _predict_roberta,
}


def build_result_html(label: str, conf: float, tickers: list, low_conf: bool) -> str:
    c         = SENTIMENT_COLORS[label]
    bar_width = int(conf * 100)

    if tickers:
        badges = "".join(
            f'<span style="background:#1d4ed8;color:#ffffff;padding:4px 12px;border-radius:20px;'
            f'font-size:12px;font-weight:700;margin:2px 4px 2px 0;display:inline-block">{t}</span>'
            for t in tickers
        )
        ticker_html = f'''
        <div style="margin-top:16px;padding-top:14px;border-top:1px solid #e2e8f0">
            <div style="font-size:11px;color:#64748b;font-weight:700;letter-spacing:0.08em;margin-bottom:8px">TICKERS DETECTED</div>
            {badges}
        </div>'''
    else:
        ticker_html = '''
        <div style="margin-top:16px;padding-top:14px;border-top:1px solid #e2e8f0">
            <div style="font-size:11px;color:#64748b;font-weight:700;letter-spacing:0.08em;margin-bottom:6px">TICKERS DETECTED</div>
            <span style="color:#94a3b8;font-size:13px">None detected</span>
        </div>'''

    flag_html = ""

    return f"""
    <div style="background:{c['bg']};border:2px solid {c['border']};border-radius:12px;
                padding:24px;font-family:'Segoe UI',sans-serif;
                box-shadow:0 4px 16px rgba(0,0,0,0.08)">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:18px">
            <span style="background:{c['badge']};color:#ffffff;padding:8px 22px;
                         border-radius:24px;font-size:15px;font-weight:800;
                         letter-spacing:0.06em;box-shadow:0 2px 6px rgba(0,0,0,0.15)">
                {label.upper()}
            </span>
            <span style="font-size:34px;font-weight:800;color:{c['text']}">
                {conf*100:.1f}%
            </span>
        </div>
        <div style="background:#e2e8f0;border-radius:6px;height:10px;overflow:hidden">
            <div style="background:{c['badge']};width:{bar_width}%;height:10px;border-radius:6px"></div>
        </div>
        <div style="font-size:11px;color:#64748b;font-weight:600;letter-spacing:0.05em;margin-top:6px">
            CONFIDENCE SCORE
        </div>
        {ticker_html}
        {flag_html}
    </div>
    """


def run_single(text: str, model_choice: str) -> str:
    if not text.strip():
        return (
            '<div style="padding:32px;color:#94a3b8;font-family:Segoe UI;text-align:center;'
            'border:2px dashed #cbd5e1;border-radius:12px;font-size:14px;background:#f8fafc">'
            'Enter a headline above and click Analyze</div>'
        )
    label, conf = MODEL_MAP[model_choice](text)
    tickers     = extract_tickers(text)
    return build_result_html(label, conf, tickers, conf < 0.60)


def run_batch(raw_text: str, model_choice: str) -> pd.DataFrame:
    lines = [l.strip() for l in raw_text.strip().splitlines() if l.strip()]
    if not lines:
        return pd.DataFrame(columns=["Headline", "Sentiment", "Confidence", "Tickers", "Flag"])
    rows = []
    for line in lines:
        label, conf = MODEL_MAP[model_choice](line)
        tickers     = extract_tickers(line)
        rows.append({
            "Headline":   (line[:80] + "...") if len(line) > 80 else line,
            "Sentiment":  label,
            "Confidence": f"{conf * 100:.1f}%",
            "Tickers":    ", ".join(tickers) if tickers else "-",
            "Flag":       "Low confidence" if conf < 0.60 else "",
        })
    return pd.DataFrame(rows)


def run_sentence_breakdown(text: str, model_choice: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if not sentences:
        return (
            '<div style="padding:20px;color:#64748b;text-align:center;font-family:Segoe UI;'
            'background:#f8fafc;border-radius:8px">No sentences detected. Paste a paragraph above.</div>'
        )
    cards = ""
    for s in sentences:
        label, conf = MODEL_MAP[model_choice](s)
        c           = SENTIMENT_COLORS[label]
        display     = (s[:110] + "...") if len(s) > 110 else s
        cards += f"""
        <div style="display:flex;align-items:center;gap:14px;padding:14px 18px;background:#ffffff;
                    border-left:4px solid {c['border']};border-radius:8px;margin-bottom:10px;
                    box-shadow:0 1px 4px rgba(0,0,0,0.06)">
            <span style="background:{c['badge']};color:#ffffff;padding:5px 14px;border-radius:20px;
                         font-size:11px;font-weight:800;white-space:nowrap;min-width:76px;text-align:center">
                {label.upper()}
            </span>
            <span style="flex:1;font-size:13px;color:#334155;line-height:1.6">{display}</span>
            <span style="font-size:14px;font-weight:700;color:{c['text']};white-space:nowrap">
                {conf*100:.0f}%
            </span>
        </div>"""
    return f'<div style="font-family:Segoe UI,sans-serif">{cards}</div>'


def run_comparison(text: str) -> str:
    if not text.strip():
        return (
            '<div style="padding:28px;color:#94a3b8;font-family:Segoe UI;text-align:center;'
            'border:2px dashed #cbd5e1;border-radius:12px;font-size:14px;background:#f8fafc">'
            'Enter a headline above and click Compare All Models</div>'
        )

    results = {}
    for name, fn in MODEL_MAP.items():
        label, conf = fn(text)
        results[name] = (label, conf)

    cards = ""
    model_labels = {
        "Naive Bayes (TF-IDF)":         ("MODEL 1", "Naive Bayes",          "TF-IDF bag-of-words"),
        "Logistic Regression (TF-IDF)": ("MODEL 2", "Logistic Regression",  "TF-IDF bag-of-words"),
        "RoBERTa + LoRA":               ("MODEL 3", "RoBERTa + LoRA",       "Transformer fine-tuned"),
    }

    for model_key, (num, name, desc) in model_labels.items():
        label, conf  = results[model_key]
        c            = SENTIMENT_COLORS[label]
        bar_width    = int(conf * 100)
        is_best      = model_key == "RoBERTa + LoRA"
        border_style = "2px solid #3b82f6" if is_best else "1px solid #e2e8f0"
        bg_style     = "#eff6ff" if is_best else "#ffffff"

        cards += f"""
        <div style="background:{bg_style};border:{border_style};border-radius:12px;
                    padding:20px;font-family:Segoe UI,sans-serif">
            <div style="font-size:10px;font-weight:700;letter-spacing:0.1em;
                        color:{'#3b82f6' if is_best else '#94a3b8'};margin-bottom:4px">
                {num}{' — RECOMMENDED' if is_best else ''}
            </div>
            <div style="font-size:14px;font-weight:700;color:#0f172a;margin-bottom:2px">{name}</div>
            <div style="font-size:11px;color:#64748b;margin-bottom:16px">{desc}</div>
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
                <span style="background:{c['badge']};color:#ffffff;padding:6px 18px;
                             border-radius:20px;font-size:13px;font-weight:800">
                    {label.upper()}
                </span>
                <span style="font-size:26px;font-weight:800;color:{c['text']}">{conf*100:.1f}%</span>
            </div>
            <div style="background:#e2e8f0;border-radius:6px;height:8px;overflow:hidden">
                <div style="background:{c['badge']};width:{bar_width}%;height:8px;border-radius:6px"></div>
            </div>
            <div style="font-size:10px;color:#94a3b8;font-weight:600;
                        letter-spacing:0.05em;margin-top:5px">CONFIDENCE</div>
        </div>"""

    return f"""
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;font-family:Segoe UI,sans-serif">
        {cards}
    </div>"""


# =======================================================================
# Gradio UI
# =======================================================================

CSS = """
/* Hide Gradio default footer */
footer, .footer { display: none !important; }
div.svelte-1rjryqp { display: none !important; }

html, body { color-scheme: light !important; }

.gradio-container {
    background-color: #f1f5f9 !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* Force all text dark */
.gradio-container, .gradio-container * {
    color-scheme: light !important;
}

/* Inputs — force white background, dark text */
.gr-text-input textarea,
textarea,
input[type="text"] {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}
textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important;
    outline: none !important;
}

/* Labels */
label, .gr-label span, .svelte-1gfkn6j {
    color: #1e293b !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* Dropdown */
.gr-dropdown select,
select {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}

/* Tabs */
.tab-nav button {
    background-color: #ffffff !important;
    color: #64748b !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    border-radius: 0 !important;
}
.tab-nav button.selected {
    color: #2563eb !important;
    border-bottom-color: #2563eb !important;
    background-color: #ffffff !important;
}

/* Buttons */
button.primary, .gr-button-primary {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 28px !important;
}
button.primary:hover {
    background-color: #1d4ed8 !important;
}

/* Table */
table thead tr th {
    background-color: #0f172a !important;
    color: #f8fafc !important;
    font-weight: 700 !important;
    font-size: 12px !important;
    padding: 10px 14px !important;
}
table tbody tr:nth-child(even) td { background-color: #f8fafc !important; }
table tbody tr:nth-child(odd)  td { background-color: #ffffff !important; }
table tbody td {
    color: #334155 !important;
    font-size: 13px !important;
    padding: 10px 14px !important;
    border-bottom: 1px solid #e2e8f0 !important;
}

/* Examples */
.gr-samples-table td {
    background: #ffffff !important;
    color: #334155 !important;
    font-size: 13px !important;
}
"""

EXAMPLES = [
    "Apple reported record quarterly earnings, beating analyst expectations by 12%",
    "Tesla shares fell sharply after missing delivery targets for the third consecutive quarter",
    "The Federal Reserve held interest rates steady amid ongoing inflation concerns",
    "NVIDIA announces a landmark partnership with Microsoft for next-generation AI chip supply",
    "Oil prices dropped significantly as OPEC signaled a possible increase in production output",
    "Goldman Sachs upgraded AMZN to a buy rating, citing strong AWS growth projections",
]

with gr.Blocks(
    css=CSS,
    title="Financial Sentiment Analyzer",
    theme=gr.themes.Default(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("DM Sans"),
    )
) as demo:

    gr.HTML("""
    <div style="background:#0f172a;padding:32px 40px;border-radius:12px;
                margin-bottom:20px;border-bottom:3px solid #3b82f6">
        <h1 style="color:#f8fafc;font-size:22px;font-weight:700;margin:0 0 8px 0">
            Financial Sentiment Analyzer
        </h1>
        <p style="color:#94a3b8;font-size:13px;margin:0;line-height:1.7">
            Classify financial news as
            <strong style="color:#4ade80">Bullish</strong>,
            <strong style="color:#f87171">Bearish</strong>, or
            <strong style="color:#cbd5e1">Neutral</strong>
            using three NLP models trained on Twitter Financial News
            and nickmuchi/financial-classification.
        </p>
    </div>
    """)

    model_dd = gr.Dropdown(
        choices=list(MODEL_MAP.keys()),
        value="RoBERTa + LoRA",
        label="Active Model",
        info="Switch to compare outputs across all three approaches.",
    )

    with gr.Tabs():

        with gr.Tab("Single Headline"):
            with gr.Row():
                with gr.Column(scale=3):
                    single_input = gr.Textbox(
                        label="Financial headline or paragraph",
                        placeholder="e.g.  Apple reported record quarterly earnings...",
                        lines=4,
                    )
                    gr.Examples(examples=EXAMPLES, inputs=single_input, label="Load an example")
                    single_btn = gr.Button("Analyze", variant="primary")
                with gr.Column(scale=2):
                    result_html = gr.HTML(
                        value=(
                            '<div style="padding:32px;color:#94a3b8;font-family:Segoe UI;'
                            'text-align:center;border:2px dashed #cbd5e1;border-radius:12px;'
                            'font-size:14px;background:#f8fafc">'
                            'Enter a headline above and click Analyze</div>'
                        )
                    )
            single_btn.click(fn=run_single, inputs=[single_input, model_dd], outputs=[result_html])

        with gr.Tab("Batch Analysis"):
            batch_input = gr.Textbox(
                label="Headlines — one per line",
                placeholder="Apple earnings beat expectations\nTesla misses delivery targets\nFed signals rate cut...",
                lines=8,
            )
            batch_btn   = gr.Button("Analyze All", variant="primary")
            batch_table = gr.Dataframe(
                headers=["Headline", "Sentiment", "Confidence", "Tickers", "Flag"],
                label="Results", interactive=False, wrap=True,
            )
            batch_btn.click(fn=run_batch, inputs=[batch_input, model_dd], outputs=[batch_table])

        with gr.Tab("Model Comparison"):
            gr.Markdown("Run the same headline through all three models at once and compare results.")
            comp_input = gr.Textbox(
                label="Financial headline or paragraph",
                placeholder="e.g.  Apple reported record quarterly earnings...",
                lines=3,
            )
            gr.Examples(examples=EXAMPLES, inputs=comp_input, label="Load an example")
            comp_btn  = gr.Button("Compare All Models", variant="primary")
            comp_out  = gr.HTML()

            gr.HTML("""
            <div style="margin-top:28px;padding-top:20px;border-top:2px solid #e2e8f0">
                <div style="font-size:13px;font-weight:700;color:#0f172a;margin-bottom:14px;
                            letter-spacing:0.03em">TEST SET EVALUATION RESULTS</div>
                <table style="width:100%;border-collapse:collapse;font-family:Segoe UI,sans-serif;font-size:13px">
                    <thead>
                        <tr>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:left;border-radius:6px 0 0 0">Model</th>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:center">Accuracy</th>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:center">Weighted F1</th>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:center">Bearish F1</th>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:center">Neutral F1</th>
                            <th style="background:#0f172a;color:#f8fafc;padding:10px 16px;text-align:center;border-radius:0 6px 0 0">Bullish F1</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="background:#f8fafc">
                            <td style="padding:10px 16px;color:#334155;font-weight:600;border-bottom:1px solid #e2e8f0">Naive Bayes (TF-IDF)</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">74.0%</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.72</td>
                            <td style="padding:10px 16px;text-align:center;color:#dc2626;font-weight:700;border-bottom:1px solid #e2e8f0">0.46</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.80</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.71</td>
                        </tr>
                        <tr style="background:#ffffff">
                            <td style="padding:10px 16px;color:#334155;font-weight:600;border-bottom:1px solid #e2e8f0">Logistic Regression (TF-IDF)</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">74.0%</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.73</td>
                            <td style="padding:10px 16px;text-align:center;color:#f59e0b;font-weight:700;border-bottom:1px solid #e2e8f0">0.51</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.81</td>
                            <td style="padding:10px 16px;text-align:center;color:#334155;border-bottom:1px solid #e2e8f0">0.70</td>
                        </tr>
                        <tr style="background:#eff6ff">
                            <td style="padding:10px 16px;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">RoBERTa + LoRA</td>
                            <td style="padding:10px 16px;text-align:center;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">81.0%</td>
                            <td style="padding:10px 16px;text-align:center;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">0.82</td>
                            <td style="padding:10px 16px;text-align:center;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">0.79</td>
                            <td style="padding:10px 16px;text-align:center;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">0.83</td>
                            <td style="padding:10px 16px;text-align:center;color:#1d4ed8;font-weight:700;border-bottom:1px solid #e2e8f0">0.80</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """)

            comp_btn.click(fn=run_comparison, inputs=[comp_input], outputs=[comp_out])

        with gr.Tab("Sentence Breakdown"):
            gr.Markdown("Paste a full paragraph — each sentence is scored individually.")
            sb_input  = gr.Textbox(
                label="Paragraph or article excerpt",
                placeholder="Paste a full paragraph from an earnings report or news article...",
                lines=6,
            )
            sb_btn    = gr.Button("Break Down", variant="primary")
            sb_output = gr.HTML()
            sb_btn.click(fn=run_sentence_breakdown, inputs=[sb_input, model_dd], outputs=[sb_output])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, inbrowser=True)
