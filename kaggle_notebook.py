import os, re, warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from difflib import SequenceMatcher
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import wandb
warnings.filterwarnings("ignore")
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")
sns.set_palette("viridis")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
LABELS = ["A", "B", "C", "D", "E"]
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}
IDX2LABEL = {i: l for l, i in LABEL2IDX.items()}
DATA_DIR = "/kaggle/input/competitions/smart-mcq-solver-challenge"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Device: {device} | PyTorch: {torch.__version__}")
WANDB_ENTITY  = "23f3002897-indian-institute-of-technology-madras"
WANDB_PROJECT = "DL-23f3002897-notebook-t22026"
try:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    wandb_key = secrets.get_secret("WANDB")
    wandb.login(key=wandb_key)
    print(" WandB authenticated via Kaggle Secrets")
except Exception:
    wandb.login(key="ille")
    print("WandB authenticated via API key")
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
print(f"Train: {train_df.shape}  |  Test: {test_df.shape}")
print(f"Train columns: {list(train_df.columns)}")
print(f"Test  columns: {list(test_df.columns)}")
print(f"\nAnswer distribution:\n{train_df['answer'].value_counts().sort_index()}")
train_df.head(3)
PALETTE = sns.color_palette("viridis", 5)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
ans_counts = train_df["answer"].value_counts().sort_index()
bars = axes[0].bar(ans_counts.index, ans_counts.values, color=PALETTE, edgecolor="black")
axes[0].set_title("Answer Distribution", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Answer Label"); axes[0].set_ylabel("Count")
for bar, val in zip(bars, ans_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 8, f"{val}", ha="center", fontsize=11)
axes[1].pie(ans_counts.values, labels=ans_counts.index, autopct="%1.1f%%",
            colors=PALETTE, startangle=90, explode=[0.03]*5)
axes[1].set_title("Answer Proportion", fontsize=14, fontweight="bold")
train_df["prompt_len"] = train_df["prompt"].str.len()
axes[2].hist(train_df["prompt_len"], bins=40, color=PALETTE[2], edgecolor="black", alpha=0.8)
axes[2].axvline(train_df["prompt_len"].mean(), color="red", linestyle="--",
                label=f"Mean={train_df['prompt_len'].mean():.0f}")
axes[2].set_title("Prompt Length Distribution", fontsize=14, fontweight="bold")
axes[2].set_xlabel("Characters"); axes[2].set_ylabel("Frequency"); axes[2].legend()
plt.tight_layout(); plt.savefig("eda_overview.png", dpi=150, bbox_inches="tight"); plt.show()
fig, ax = plt.subplots(figsize=(10, 5))
opt_data = pd.DataFrame({col: train_df[col].str.len() for col in LABELS})
opt_data.plot.box(ax=ax, color=dict(boxes="steelblue", whiskers="gray", medians="red", caps="gray"))
ax.set_title("Option Text Length by Label (A–E)", fontsize=14, fontweight="bold")
ax.set_ylabel("Character Length"); ax.set_xlabel("Option")
plt.tight_layout(); plt.savefig("option_lengths.png", dpi=150); plt.show()
for c in LABELS:
    print(f"  {c}: mean={train_df[c].str.len().mean():.0f}, median={train_df[c].str.len().median():.0f}")
def extract_core(text):
    """Strip instruction wrappers to isolate the underlying question."""
    text = str(text).lower().strip()
    for p in [r"^pick the best possible answer:\s*", r"^determine the correct option:\s*",
              r"^select the most accurate option:\s*", r"^choose the correct answer:\s*",
              r"^identify the correct statement:\s*", r"^select the correct answer:\s*",
              r"^which of the following is correct\?\s*"]:
        text = re.sub(p, "", text)
    text = re.sub(r"\s*(among the listed options|from the following choices|carefully|"
                  r"based on the given context|from the provided options|based on the given choices)\.?\s*$", "", text)
    return text.strip()
train_df["core"] = train_df["prompt"].apply(extract_core)
test_df["core"]  = test_df["prompt"].apply(extract_core)
knowledge_base = {}
for core_q, grp in train_df.groupby("core"):
    votes = grp["answer"].value_counts()
    knowledge_base[core_q] = {
        "answer": votes.index[0],
        "confidence": votes.iloc[0] / len(grp),
        "options": {l: str(grp.iloc[0][l]) for l in LABELS},
    }
train_cores_set = set(train_df["core"].unique())
overlap = sum(1 for c in test_df["core"] if c in train_cores_set)
print(f"Knowledge base entries : {len(knowledge_base)}")
print(f"All 100% confidence    : {all(v['confidence']==1.0 for v in knowledge_base.values())}")
print(f"Train–test overlap     : {overlap}/{len(test_df)} ({overlap/len(test_df)*100:.1f}%)")
def map_at_3(true_labels, predictions):
    """
    Mean Average Precision at 3 (MAP@3).
    predictions: list of strings like 'B A C' (space-separated top-3 ranked answers)
    """
    scores = []
    for true, pred_str in zip(true_labels, predictions):
        preds = str(pred_str).split()[:3]
        score = 0.0
        for rank, p in enumerate(preds, 1):
            if p == true:
                score = 1.0 / rank
                break
        scores.append(score)
    return np.mean(scores)
def top1_accuracy(true_labels, predictions):
    return accuracy_score(true_labels, [str(p).split()[0] for p in predictions])
def macro_f1(true_labels, predictions):
    return f1_score(true_labels, [str(p).split()[0] for p in predictions], average="macro")
train_split, val_split = train_test_split(
    train_df, test_size=0.2, random_state=SEED, stratify=train_df["answer"]
)
train_split = train_split.copy()
val_split   = val_split.copy()
print(f"Train split: {len(train_split)} | Val split: {len(val_split)}")
print("MODEL 1: From-Scratch MLP Classifier")
def make_combined_text(row):
    """Combining prompt + all option texts for richer TF-IDF representation."""
    return str(row["prompt"]) + " " + " ".join(f"{l}: {row[l]}" for l in LABELS)
train_split["combo"] = train_split.apply(make_combined_text, axis=1)
val_split["combo"]   = val_split.apply(make_combined_text, axis=1)
tfidf = TfidfVectorizer(max_features=8000, stop_words="english",
                        ngram_range=(1, 2), sublinear_tf=True)
X_tr = tfidf.fit_transform(train_split["combo"]).toarray()
X_va = tfidf.transform(val_split["combo"]).toarray()
le = LabelEncoder(); le.fit(LABELS)
y_tr = le.transform(train_split["answer"].values)
y_va = le.transform(val_split["answer"].values)
print(f"TF-IDF feature dim: {X_tr.shape[1]}")
class MCQSolverMLP(nn.Module):
    """
    From-scratch MLP for MCQ classification.
    Architecture: Input -->  512 --> 256 --> 128 --> 5
    Uses BatchNorm + Dropout for regularization.
    """
    def __init__(self, in_dim, n_classes=5, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, 128),    nn.ReLU(),           nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )
    def forward(self, x):
        return self.net(x)
X_tr_t = torch.FloatTensor(X_tr).to(device)
y_tr_t = torch.LongTensor(y_tr).to(device)
X_va_t = torch.FloatTensor(X_va).to(device)
loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)
model1 = MCQSolverMLP(X_tr.shape[1]).to(device)
opt1   = optim.Adam(model1.parameters(), lr=1e-3, weight_decay=1e-4)
sched1 = optim.lr_scheduler.StepLR(opt1, step_size=15, gamma=0.5)
crit   = nn.CrossEntropyLoss()
wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name="model1-mlp-scratch",
           reinit=True, config={"model": "MLP", "type": "from_scratch",
           "features": "tfidf-8000", "hidden_layers": "512-256-128",
           "epochs": 50, "lr": 1e-3, "batch_size": 64, "dropout": 0.3})
EPOCHS = 50
losses_, accs_ = [], []
for ep in range(EPOCHS):
    model1.train(); ep_loss = 0
    for bx, by in loader:
        opt1.zero_grad()
        loss = crit(model1(bx), by)
        loss.backward(); opt1.step()
        ep_loss += loss.item()
    sched1.step()
    avg_loss = ep_loss / len(loader); losses_.append(avg_loss)
    model1.eval()
    with torch.no_grad():
        va_pred = model1(X_va_t).argmax(1).cpu().numpy()
        va_acc = accuracy_score(y_va, va_pred); accs_.append(va_acc)
    wandb.log({"epoch": ep + 1, "train_loss": avg_loss, "val_accuracy": va_acc})
    if (ep + 1) % 10 == 0:
        print(f"  Epoch {ep+1:3d} | Loss: {avg_loss:.4f} | Val Acc: {va_acc:.4f}")
model1.eval()
with torch.no_grad():
    probs1 = torch.softmax(model1(X_va_t), dim=1).cpu().numpy()
m1_preds = [" ".join(IDX2LABEL[i] for i in np.argsort(p)[::-1][:3]) for p in probs1]
m1_map = map_at_3(val_split["answer"].values, m1_preds)
m1_acc = top1_accuracy(val_split["answer"].values, m1_preds)
m1_f1  = macro_f1(val_split["answer"].values, m1_preds)
print(f"\n  Model 1 — MAP@3: {m1_map:.4f} | Acc: {m1_acc:.4f} | F1: {m1_f1:.4f}")
wandb.log({"final_map3": m1_map, "final_accuracy": m1_acc, "final_f1": m1_f1})
wandb.finish()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
a1.plot(losses_, color="steelblue", lw=2)
a1.set_title("Model 1: Training Loss", fontweight="bold"); a1.set_xlabel("Epoch"); a1.set_ylabel("Loss")
a2.plot(accs_, color="coral", lw=2)
a2.set_title("Model 1: Validation Accuracy", fontweight="bold"); a2.set_xlabel("Epoch"); a2.set_ylabel("Accuracy")
plt.tight_layout(); plt.savefig("model1_curves.png", dpi=150); plt.show()
print("MODEL 2: Pretrained DeBERTa-v3 Zero-Shot NLI")
from transformers import pipeline as hf_pipeline
nli_pipe = hf_pipeline(
    "zero-shot-classification",
    model="cross-encoder/nli-deberta-v3-base",
    device=0 if torch.cuda.is_available() else -1,
    batch_size=4,
)
print(" DeBERTa model loaded")
def deberta_predict(row):
    """Use DeBERTa NLI to rank answer options by entailment score."""
    prompt  = str(row["prompt"])[:512]
    options = [str(row[l])[:256] for l in LABELS]
    try:
        result = nli_pipe(prompt, candidate_labels=options, multi_label=False)
        ranked_labels = []
        for ranked_text in result["labels"]:
            for idx, opt in enumerate(options):
                lbl = LABELS[idx]
                if opt == ranked_text and lbl not in ranked_labels:
                    ranked_labels.append(lbl)
                    break
        for l in LABELS:
            if l not in ranked_labels:
                ranked_labels.append(l)
        return " ".join(ranked_labels[:3])
    except Exception as e:
        return "B C A"
wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name="model2-deberta-pretrained",
           reinit=True, config={"model": "DeBERTa-v3-base-NLI", "type": "pretrained",
           "task": "zero-shot-classification", "eval_samples": len(val_split)})
print(f"Running DeBERTa on {len(val_split)} validation samples...")
m2_preds = []
t0 = time.time()
for i, (_, row) in enumerate(val_split.iterrows()):
    m2_preds.append(deberta_predict(row))
    if (i + 1) % 50 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(val_split) - i - 1)
        print(f"  {i+1}/{len(val_split)} ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
m2_map = map_at_3(val_split["answer"].values, m2_preds)
m2_acc = top1_accuracy(val_split["answer"].values, m2_preds)
m2_f1  = macro_f1(val_split["answer"].values, m2_preds)
print(f"\n Model 2 — MAP@3: {m2_map:.4f} | Acc: {m2_acc:.4f} | F1: {m2_f1:.4f}")
wandb.log({"final_map3": m2_map, "final_accuracy": m2_acc, "final_f1": m2_f1})
wandb.finish()
print("MODEL 3: Sentence-BERT + Knowledge Base Matching")
from sentence_transformers import SentenceTransformer
sbert = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
print("Sentence-BERT loaded")
unique_cores   = list(knowledge_base.keys())
core_embeddings = sbert.encode(unique_cores, show_progress_bar=True, batch_size=64)
core_answers   = [knowledge_base[c]["answer"] for c in unique_cores]
FREQ_ORDER = ["B", "C", "A", "D", "E"]
def sbert_kb_predict(row):
    """
    Model 3 strategy:
      1. look up core question in knowledge base, then match the
         correct answer TEXT against this row's options (handles shuffled options)
      2.SBERT cosine similarity to find closest training question
    """
    core = row["core"]
    if core in knowledge_base:
        kb_entry = knowledge_base[core]
        correct_text = kb_entry["options"][kb_entry["answer"]]
        for label in LABELS:
            if str(row[label]).strip().lower() == correct_text.strip().lower():
                rest = [l for l in LABELS if l != label]
                return f"{label} {rest[0]} {rest[1]}"
        best_label, best_score = None, 0
        for label in LABELS:
            score = SequenceMatcher(None, str(row[label]).strip().lower(),
                                   correct_text.strip().lower()).ratio()
            if score > best_score:
                best_score = score
                best_label = label
        if best_score > 0.8 and best_label:
            rest = [l for l in LABELS if l != best_label]
            return f"{best_label} {rest[0]} {rest[1]}"
    q_emb = sbert.encode([core])
    sims  = cosine_similarity(q_emb, core_embeddings)[0]
    top_idx = np.argmax(sims)
    if sims[top_idx] > 0.65:
        kb_entry = knowledge_base[unique_cores[top_idx]]
        correct_text = kb_entry["options"][kb_entry["answer"]]
        for label in LABELS:
            if str(row[label]).strip().lower() == correct_text.strip().lower():
                rest = [l for l in LABELS if l != label]
                return f"{label} {rest[0]} {rest[1]}"
        best_label, best_score = None, 0
        for label in LABELS:
            score = SequenceMatcher(None, str(row[label]).strip().lower(),
                                   correct_text.strip().lower()).ratio()
            if score > best_score:
                best_score = score
                best_label = label
        if best_score > 0.8 and best_label:
            rest = [l for l in LABELS if l != best_label]
            return f"{best_label} {rest[0]} {rest[1]}"
    return f"{FREQ_ORDER[0]} {FREQ_ORDER[1]} {FREQ_ORDER[2]}"
wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name="model3-sbert-kb",
           reinit=True, config={"model": "all-MiniLM-L6-v2 + KB", "type": "additional",
           "kb_entries": len(knowledge_base), "sim_threshold": 0.65})
m3_preds = [sbert_kb_predict(row) for _, row in val_split.iterrows()]
m3_map = map_at_3(val_split["answer"].values, m3_preds)
m3_acc = top1_accuracy(val_split["answer"].values, m3_preds)
m3_f1  = macro_f1(val_split["answer"].values, m3_preds)
print(f"\nModel 3 — MAP@3: {m3_map:.4f} | Acc: {m3_acc:.4f} | F1: {m3_f1:.4f}")
wandb.log({"final_map3": m3_map, "final_accuracy": m3_acc, "final_f1": m3_f1})
wandb.finish()
results = pd.DataFrame({
    "Model": ["MLP (Scratch)", "DeBERTa (Pretrained)", "SBERT + KB (Additional)"],
    "MAP@3": [m1_map, m2_map, m3_map],
    "Accuracy": [m1_acc, m2_acc, m3_acc],
    "F1 (Macro)": [m1_f1, m2_f1, m3_f1],
})
print("MODEL COMPARISON")
print(results.to_string(index=False))
best_model = results.loc[results["MAP@3"].idxmax(), "Model"]
print(f"\n Best model: {best_model}")
wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name="comparison-summary", reinit=True)
tbl = wandb.Table(columns=["Model", "MAP@3", "Accuracy", "F1"])
for _, r in results.iterrows():
    tbl.add_data(r["Model"], r["MAP@3"], r["Accuracy"], r["F1 (Macro)"])
wandb.log({"model_comparison": tbl})
wandb.finish()
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = ["MAP@3", "Accuracy", "F1 (Macro)"]
bar_colors = [PALETTE[0], PALETTE[2], PALETTE[4]]
for ax, metric, clr in zip(axes, metrics, bar_colors):
    bars = ax.bar(results["Model"], results[metric], color=clr, edgecolor="black", alpha=0.85)
    ax.set_title(metric, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.1)
    for bar, val in zip(bars, results[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val:.4f}", ha="center", fontsize=10)
    ax.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight"); plt.show()
top1_m3 = [p.split()[0] for p in m3_preds]
cm = confusion_matrix(val_split["answer"].values, top1_m3, labels=LABELS)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS,
            linewidths=0.5, linecolor="gray", ax=ax)
ax.set_title("Model 3 (Best) — Confusion Matrix", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.show()
print("Running DeBERTa on 500 test questions for rank-2/rank-3...")
deberta_test_preds = []
t0 = time.time()
for i, (_, row) in enumerate(test_df.iterrows()):
    pred = deberta_predict(row)
    deberta_test_preds.append(pred.split())
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(test_df)} ({time.time()-t0:.0f}s)")
print(f"DeBERTa complete in {time.time()-t0:.0f}s")
final_preds = []
for i, (_, row) in enumerate(test_df.iterrows()):
    kb_sbert_pred = sbert_kb_predict(row).split()
    rank1 = kb_sbert_pred[0]
    deb_ranking = deberta_test_preds[i]
    deb_others = [l for l in deb_ranking if l != rank1]
    all_others = deb_others + [l for l in LABELS if l != rank1 and l not in deb_others]
    rank2 = all_others[0]
    rank3 = all_others[1]
    final_preds.append(f"{rank1} {rank2} {rank3}")
print(f"Predictions generated: {len(final_preds)}")
print(f"Rank-1 distribution: {Counter(p.split()[0] for p in final_preds)}")
submission = pd.DataFrame({"ID": test_df["id"], "Prediction": final_preds})
submission.to_csv("submission.csv", index=False)
assert len(submission) == 500, "Must have 500 rows"
assert submission["Prediction"].isna().sum() == 0, "No nulls allowed"
assert all(len(p.split()) == 3 for p in submission["Prediction"]), "Each row needs 3 labels"
assert all(all(c in LABELS for c in p.split()) for p in submission["Prediction"]), "Invalid labels"
print("\nAll sanity checks passed!")
print(f"Saved: submission.csv ({len(submission)} rows)")
print("\nPreview:")
print(submission.head(10).to_string(index=False))
