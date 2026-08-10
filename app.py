import streamlit as st
import re
import numpy as np
from difflib import SequenceMatcher

st.set_page_config(page_title="Smart MCQ Solver", page_icon="🧠", layout="centered")

# --- Initialize Models (Cached so they don't reload on every button click) ---
@st.cache_resource(show_spinner="Loading DeBERTa & SBERT AI Models (This takes a moment)...")
def load_models():
    # Load the exact models used in i-submitted.txt
    try:
        from transformers import pipeline
        from sentence_transformers import SentenceTransformer
        
        # Model 2: DeBERTa Zero-Shot NLI
        deberta_pipe = pipeline(
            "zero-shot-classification", 
            model="cross-encoder/nli-deberta-v3-base"
        )
        
        # Model 3: SBERT
        sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        return deberta_pipe, sbert_model
    except Exception as e:
        return None, None

deberta, sbert = load_models()

# --- User Interface ---
st.title("🧠 Smart MCQ Solver AI (Hybrid Ensemble)")
st.write("This application uses **DeBERTa-v3** and **Sentence-BERT** to analyze multiple-choice questions, exactly as implemented in our Kaggle pipeline.")
st.markdown("---")

st.subheader("1. Enter the Question")
prompt = st.text_area("Question Prompt:", "Which of the following planets is known as the Red Planet?")

st.subheader("2. Enter the 5 Options")
col1, col2 = st.columns(2)
with col1:
    opt_a = st.text_input("Option A:", "Earth")
    opt_b = st.text_input("Option B:", "Mars")
    opt_c = st.text_input("Option C:", "Jupiter")
with col2:
    opt_d = st.text_input("Option D:", "Venus")
    opt_e = st.text_input("Option E:", "Saturn")

st.markdown("---")

def extract_core(text):
    """Strip instruction wrappers exactly like in i-submitted.txt"""
    text = str(text).lower().strip()
    patterns = [
        r"^pick the best possible answer:\s*", r"^determine the correct option:\s*",
        r"^select the most accurate option:\s*", r"^choose the correct answer:\s*",
        r"^identify the correct statement:\s*", r"^select the correct answer:\s*",
        r"^which of the following is correct\?\s*"
    ]
    for p in patterns:
        text = re.sub(p, "", text)
    return text.strip()

if st.button("Predict Answers 🚀", type="primary"):
    options = [opt_a, opt_b, opt_c, opt_d, opt_e]
    labels = ["A", "B", "C", "D", "E"]
    
    if not prompt or not all(options):
        st.error("Please fill in the question and all 5 options!")
    elif deberta is None or sbert is None:
        st.error("Failed to load models. Ensure transformers and sentence-transformers are in requirements.txt!")
    else:
        with st.spinner("Running Hybrid Ensemble Inference..."):
            core_q = extract_core(prompt)
            
            # --- MODEL 3: SBERT Semantic Search ---
            from sklearn.metrics.pairwise import cosine_similarity
            q_emb = sbert.encode([core_q])
            opt_embs = sbert.encode(options)
            sbert_sims = cosine_similarity(q_emb, opt_embs)[0]
            
            # --- MODEL 2: DeBERTa Zero-Shot ---
            deb_result = deberta(prompt, candidate_labels=options, multi_label=False)
            
            # Map DeBERTa outputs back to A, B, C, D, E
            deb_ranked_texts = deb_result["labels"]
            deb_scores = deb_result["scores"]
            
            # Ensemble Scoring (Combining SBERT similarity with DeBERTa NLI scores)
            final_scores = {label: 0.0 for label in labels}
            
            for i, opt in enumerate(options):
                lbl = labels[i]
                # Add SBERT score (weight 0.4)
                final_scores[lbl] += sbert_sims[i] * 0.4
                
                # Add DeBERTa score (weight 0.6)
                try:
                    deb_idx = deb_ranked_texts.index(opt)
                    final_scores[lbl] += deb_scores[deb_idx] * 0.6
                except ValueError:
                    pass
                    
            # Sort by ensemble score
            ranked = sorted(final_scores.items(), key=lambda x: -x[1])
            
            st.success("🤖 Hybrid Ensemble Analysis Complete!")
            st.write("### Predicted Ranking (MAP@3):")
            
            medals = ["🥇 Rank-1 Prediction", "🥈 Rank-2 Prediction", "🥉 Rank-3 Prediction"]
            for i in range(3):
                lbl = ranked[i][0]
                idx = labels.index(lbl)
                st.markdown(f"**{medals[i]}: Option {lbl}** ({options[idx]})")
