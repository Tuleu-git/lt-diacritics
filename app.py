"""
Live demo: restore Lithuanian diacritics.

Run locally:   streamlit run app.py
"""


import html
import os
import pickle

import streamlit as st

from src.baselines import LinearPerChar, WordLookup
from src.predict import Restorer
from src.text import AMBIGUOUS, strip

MAX_CHARS = 2000
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

st.set_page_config(page_title="Lietuviškos raidės", page_icon="🇱🇹", layout="centered")


@st.cache_resource
def load_models():
    m = {}
    for kind, label in [("bilstm", "BiLSTM (main model)"),
                        ("transformer", "Transformer (alternative)")]:
        path = os.path.join(MODELS, f"{kind}.pt")
        if os.path.exists(path):
            m[label] = Restorer.load(path)
    path = os.path.join(MODELS, "linear.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            m["Linear model (baseline)"] = LinearPerChar.from_state(pickle.load(f))
    path = os.path.join(MODELS, "word_lookup.pkl")
    if os.path.exists(path):
        wl = WordLookup()
        with open(path, "rb") as f:
            wl.best = pickle.load(f)
        m["Most frequent spelling (baseline)"] = wl
    return m


def render(restored, stripped, gold=None, probs=None, low_conf=0.75):
    """
    HTML: 
    green = diacritic added,
    red = wrong (if we know the answer),
    dotted underline = the model was unsure.
    """

    out = []
    for i, (r, s) in enumerate(zip(restored, stripped)):
        ch = html.escape(r)
        style = []
        title = ""
        if gold is not None and r != gold[i]:
            style.append("background:#ffd6d6;color:#a40000;font-weight:700")
            title = f"should be '{gold[i]}'"
        elif r != s:
            style.append("background:#d9f2df;color:#0b6b2b;font-weight:700")
        if probs is not None and s.lower() in AMBIGUOUS:
            conf = float(probs[i].max())
            if conf < low_conf:
                style.append("border-bottom:2px dotted #c77700")
                title = (title + " " if title else "") + f"confidence {conf:.0%}"
        if style:
            out.append(f'<span style="{";".join(style)}" title="{html.escape(title)}">{ch}</span>')
        else:
            out.append(ch)
    return ('<div style="font-size:1.35rem;line-height:2.1rem;padding:0.8rem 1rem;'
            'border:1px solid #ddd;border-radius:8px;white-space:pre-wrap">'
            + "".join(out) + "</div>")


st.title("Lietuviškos raidės be vargo")
st.caption("Type Lithuanian **without** ą, č, ę, ė, į, š, ų, ū, ž; the model puts them back.")

models = load_models()
if not models:
    st.error("No trained models found in the models/ folder. Train them first (see README).")
    st.stop()

choice = st.selectbox("Model", list(models))
mode = st.radio(
    "What are you typing?",
    ["Text without diacritics (restore it)",
     "Correct Lithuanian (test the model: we strip it, restore it, and mark mistakes)"],
)
examples = ["as labai myliu lietuviu kalba",
            "rytoj vaziuosiu i Kauna aplankyti senelius",
            "Sveiki, ar galetumete atsiusti saskaita uz sausio menesi?"]
ex = st.selectbox("…or pick an example", ["(type your own)"] + examples)
text = st.text_area("Your text", value="" if ex == "(type your own)" else ex,
                    height=120, max_chars=MAX_CHARS)

if text.strip():
    testing = mode.startswith("Correct")
    gold = text if testing else None
    stripped = strip(text)
    model = models[choice]
    restored = model.restore(stripped)
    if not testing:
        # keep any diacritics the user already typed themselves
        restored = "".join(t if t != s else r for t, s, r in zip(text, stripped, restored))
    probs = model.probs(stripped) if isinstance(model, Restorer) else None

    st.markdown("**Result**")
    st.markdown(render(restored, stripped, gold, probs), unsafe_allow_html=True)
    st.code(restored, language=None)

    if testing:
        words_g, words_r = text.split(), restored.split()
        wrong = [(g, r) for g, r in zip(words_g, words_r) if g != r]
        n_amb = sum(ch.lower() in AMBIGUOUS for ch in stripped)
        n_bad = sum(a != b for a, b in zip(restored, text))
        c1, c2 = st.columns(2)
        c1.metric("Words correct", f"{len(words_g) - len(wrong)}/{len(words_g)}")
        c2.metric("Letters to decide, correct", f"{n_amb - n_bad}/{n_amb}")
        if wrong:
            st.markdown("**Mistakes:** " + ", ".join(f"*{r}* → should be **{g}**" for g, r in wrong))
        else:
            st.success("Perfect: every word restored correctly.")
    if probs is not None:
        st.caption("Green = diacritic added. Red = wrong. Dotted underline = the model was "
                   "less than 75% sure. Hover a letter for details.")

    with st.expander("Compare all models on this text"):
        for name, m in models.items():
            r = m.restore(stripped)
            st.markdown(f"**{name}**")
            st.markdown(render(r, stripped, gold), unsafe_allow_html=True)
else:
    st.info("Type something above, e.g. *labas rytas, kaip sekasi?*")
