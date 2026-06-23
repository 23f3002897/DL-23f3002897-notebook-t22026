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
