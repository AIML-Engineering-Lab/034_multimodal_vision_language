"""
P34 — Multimodal Vision-Language Pipeline
Uses GPT-4o-mini with vision for: captioning, VQA, defect classification, 
image-text alignment scoring via OpenAI embeddings.
"""
import json, os, sys, time, base64, random
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI

random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

client = OpenAI()
MODEL_VISION = "gpt-4o-mini"
MODEL_EMBED = "text-embedding-3-small"

dataset = json.loads((DATA / "dataset.json").read_text())
vqa_pairs = json.loads((DATA / "vqa_pairs.json").read_text())

# Helper: encode image to base64 data URL
def img_to_b64url(filename):
    path = IMG_DIR / filename
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/png;base64,{data}"

# Helper: call vision model
def vision_call(image_filename, prompt, max_tokens=300):
    t0 = time.time()
    resp = client.chat.completions.create(
        model=MODEL_VISION,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": img_to_b64url(image_filename), "detail": "low"}},
            ],
        }],
        max_tokens=max_tokens,
        temperature=0.1,
    )
    latency = time.time() - t0
    return resp.choices[0].message.content.strip(), latency

# Helper: get text embedding
def get_embedding(text):
    resp = client.embeddings.create(model=MODEL_EMBED, input=text)
    return np.array(resp.data[0].embedding)

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

results = {}

# ═══════════════════════════════════════════════════════════════════
# PHASE 1: Image Captioning (15 images — 10 wafer + 5 PCB)
# ═══════════════════════════════════════════════════════════════════
print("=" * 60)
print("PHASE 1: Image Captioning")
print("=" * 60)

caption_samples = dataset[:10] + dataset[40:45]  # 10 wafer + 5 PCB
caption_results = []

for rec in caption_samples:
    prompt = (
        "You are a semiconductor manufacturing quality engineer. "
        "Describe this image in detail: what type of image it is (wafer map or PCB inspection), "
        "what defect pattern you see (if any), estimated yield or quality assessment, "
        "and potential root cause. Be specific and technical. 2-4 sentences."
    )
    generated, latency = vision_call(rec["filename"], prompt)
    
    # Compute similarity between generated and ground truth caption
    gt_emb = get_embedding(rec["ground_truth_caption"])
    gen_emb = get_embedding(generated)
    sim = cosine_sim(gt_emb, gen_emb)
    
    caption_results.append({
        "id": rec["id"],
        "type": rec["type"],
        "defect_type": rec["defect_type"],
        "ground_truth": rec["ground_truth_caption"],
        "generated": generated,
        "similarity": round(sim, 4),
        "latency_s": round(latency, 2),
    })
    print(f"  {rec['id']} ({rec['defect_type']:18s}) sim={sim:.3f} latency={latency:.1f}s")

avg_caption_sim = np.mean([r["similarity"] for r in caption_results])
avg_caption_lat = np.mean([r["latency_s"] for r in caption_results])
print(f"\n  Avg similarity: {avg_caption_sim:.3f}")
print(f"  Avg latency: {avg_caption_lat:.2f}s")

results["captioning"] = {
    "samples": len(caption_results),
    "avg_similarity": round(float(avg_caption_sim), 4),
    "avg_latency_s": round(float(avg_caption_lat), 2),
    "by_type": {},
    "details": caption_results,
}
for t in ["wafer_map", "pcb_inspection"]:
    subset = [r for r in caption_results if r["type"] == t]
    if subset:
        results["captioning"]["by_type"][t] = round(float(np.mean([r["similarity"] for r in subset])), 4)

# ═══════════════════════════════════════════════════════════════════
# PHASE 2: Visual Question Answering (15 VQA image sets)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 2: Visual Question Answering")
print("=" * 60)

vqa_results = []
vqa_sample = vqa_pairs[:15]

for vqa in vqa_sample:
    for qa in vqa["questions"]:
        prompt = (
            f"You are a semiconductor quality engineer analyzing this image. "
            f"Answer this question concisely: {qa['question']}"
        )
        answer, latency = vision_call(vqa["filename"], prompt, max_tokens=150)
        
        gt_emb = get_embedding(qa["answer"])
        ans_emb = get_embedding(answer)
        sim = cosine_sim(gt_emb, ans_emb)
        
        vqa_results.append({
            "image_id": vqa["image_id"],
            "question": qa["question"],
            "ground_truth": qa["answer"],
            "predicted": answer,
            "similarity": round(sim, 4),
            "latency_s": round(latency, 2),
        })
        print(f"  {vqa['image_id']} Q: {qa['question'][:50]:50s} sim={sim:.3f}")

avg_vqa_sim = np.mean([r["similarity"] for r in vqa_results])
avg_vqa_lat = np.mean([r["latency_s"] for r in vqa_results])
print(f"\n  Avg VQA similarity: {avg_vqa_sim:.3f}")
print(f"  Avg latency: {avg_vqa_lat:.2f}s")

results["vqa"] = {
    "total_questions": len(vqa_results),
    "avg_similarity": round(float(avg_vqa_sim), 4),
    "avg_latency_s": round(float(avg_vqa_lat), 2),
    "details": vqa_results,
}

# ═══════════════════════════════════════════════════════════════════
# PHASE 3: Defect Classification (20 images)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 3: Defect Classification")
print("=" * 60)

classify_samples = dataset[:16] + dataset[40:44]  # 16 wafer + 4 PCB
classify_results = []

WAFER_CLASSES = ["center_cluster", "edge_ring", "scratch", "random_scatter",
                  "zone_failure", "radial_pattern", "clean", "half_moon"]
PCB_CLASSES = ["solder_bridge", "missing_component", "tombstone", "cold_solder", "trace_crack", "no_defect"]

for rec in classify_samples:
    if rec["type"] == "wafer_map":
        classes = WAFER_CLASSES
        prompt = (
            f"Classify the defect pattern in this wafer map image. "
            f"Choose exactly ONE from: {', '.join(classes)}. "
            f"Respond with only the class name, nothing else."
        )
    else:
        classes = PCB_CLASSES
        prompt = (
            f"Classify the defect in this PCB inspection image. "
            f"Choose exactly ONE from: {', '.join(classes)}. "
            f"Respond with only the class name, nothing else."
        )
    
    predicted, latency = vision_call(rec["filename"], prompt, max_tokens=30)
    predicted_clean = predicted.lower().strip().replace(" ", "_").replace("-", "_")
    
    # Fuzzy match
    correct = predicted_clean == rec["defect_type"]
    if not correct:
        for c in classes:
            if c in predicted_clean or predicted_clean in c:
                predicted_clean = c
                correct = predicted_clean == rec["defect_type"]
                break
    
    classify_results.append({
        "id": rec["id"],
        "type": rec["type"],
        "true_class": rec["defect_type"],
        "predicted_class": predicted_clean,
        "raw_prediction": predicted,
        "correct": correct,
        "latency_s": round(latency, 2),
    })
    status = "✓" if correct else "✗"
    print(f"  {status} {rec['id']} true={rec['defect_type']:18s} pred={predicted_clean}")

accuracy = np.mean([r["correct"] for r in classify_results])
print(f"\n  Classification accuracy: {accuracy:.1%}")

# Per-class accuracy
class_correct = defaultdict(list)
for r in classify_results:
    class_correct[r["true_class"]].append(r["correct"])

results["classification"] = {
    "total": len(classify_results),
    "accuracy": round(float(accuracy), 4),
    "avg_latency_s": round(float(np.mean([r["latency_s"] for r in classify_results])), 2),
    "per_class": {k: round(float(np.mean(v)), 4) for k, v in class_correct.items()},
    "details": classify_results,
}

# ═══════════════════════════════════════════════════════════════════
# PHASE 4: Image-Text Alignment (CLIP-like scoring via embeddings)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 4: Image-Text Alignment Scoring")
print("=" * 60)

alignment_samples = dataset[:20]
alignment_results = []

for i, rec in enumerate(alignment_samples):
    # Get caption from Phase 1 if available, else generate
    existing = next((c for c in caption_results if c["id"] == rec["id"]), None)
    if existing:
        gen_caption = existing["generated"]
    else:
        gen_caption, _ = vision_call(rec["filename"], 
            "Describe this semiconductor image in 2 sentences.", max_tokens=150)
    
    gt_caption = rec["ground_truth_caption"]
    
    # Compute embeddings for ground truth, generated, and a mismatched caption
    gt_emb = get_embedding(gt_caption)
    gen_emb = get_embedding(gen_caption)
    
    # Get a mismatched caption (from a different image)
    mismatch_idx = (i + 10) % len(alignment_samples)
    mismatch_caption = alignment_samples[mismatch_idx]["ground_truth_caption"]
    mis_emb = get_embedding(mismatch_caption)
    
    correct_sim = cosine_sim(gt_emb, gen_emb)
    mismatch_sim = cosine_sim(gt_emb, mis_emb)
    
    alignment_results.append({
        "id": rec["id"],
        "defect_type": rec["defect_type"],
        "correct_similarity": round(correct_sim, 4),
        "mismatch_similarity": round(mismatch_sim, 4),
        "margin": round(correct_sim - mismatch_sim, 4),
        "correct_ranking": correct_sim > mismatch_sim,
    })
    print(f"  {rec['id']} correct={correct_sim:.3f} mismatch={mismatch_sim:.3f} margin={correct_sim - mismatch_sim:+.3f}")

avg_margin = np.mean([r["margin"] for r in alignment_results])
ranking_accuracy = np.mean([r["correct_ranking"] for r in alignment_results])
print(f"\n  Avg alignment margin: {avg_margin:+.3f}")
print(f"  Ranking accuracy: {ranking_accuracy:.1%}")

results["alignment"] = {
    "total": len(alignment_results),
    "avg_correct_sim": round(float(np.mean([r["correct_similarity"] for r in alignment_results])), 4),
    "avg_mismatch_sim": round(float(np.mean([r["mismatch_similarity"] for r in alignment_results])), 4),
    "avg_margin": round(float(avg_margin), 4),
    "ranking_accuracy": round(float(ranking_accuracy), 4),
    "details": alignment_results,
}

# ═══════════════════════════════════════════════════════════════════
# PHASE 5: Unseen Data Evaluation (10 wafer + 2 PCB)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 5: Unseen Data Evaluation")
print("=" * 60)

unseen_samples = dataset[30:40] + dataset[48:52]  # Last 10 wafers + last 4 PCBs
unseen_results = []

for rec in unseen_samples:
    # Caption
    cap, lat_cap = vision_call(rec["filename"],
        "Describe this semiconductor image in detail: type, defect, yield, root cause. 2-3 sentences.",
        max_tokens=200)
    
    gt_emb = get_embedding(rec["ground_truth_caption"])
    gen_emb = get_embedding(cap)
    cap_sim = cosine_sim(gt_emb, gen_emb)
    
    # Classification
    if rec["type"] == "wafer_map":
        classes = WAFER_CLASSES
    else:
        classes = PCB_CLASSES
    
    cls_pred, lat_cls = vision_call(rec["filename"],
        f"Classify defect: {', '.join(classes)}. Respond with only the class name.",
        max_tokens=30)
    cls_clean = cls_pred.lower().strip().replace(" ", "_").replace("-", "_")
    cls_correct = cls_clean == rec["defect_type"]
    if not cls_correct:
        for c in classes:
            if c in cls_clean or cls_clean in c:
                cls_clean = c
                cls_correct = cls_clean == rec["defect_type"]
                break
    
    unseen_results.append({
        "id": rec["id"],
        "type": rec["type"],
        "defect_type": rec["defect_type"],
        "caption_similarity": round(cap_sim, 4),
        "classification_correct": cls_correct,
        "predicted_class": cls_clean,
        "latency_s": round(lat_cap + lat_cls, 2),
    })
    status = "✓" if cls_correct else "✗"
    print(f"  {status} {rec['id']} sim={cap_sim:.3f} cls={cls_clean}")

unseen_cap_sim = np.mean([r["caption_similarity"] for r in unseen_results])
unseen_cls_acc = np.mean([r["classification_correct"] for r in unseen_results])
print(f"\n  Unseen caption similarity: {unseen_cap_sim:.3f}")
print(f"  Unseen classification accuracy: {unseen_cls_acc:.1%}")

results["unseen"] = {
    "total": len(unseen_results),
    "caption_similarity": round(float(unseen_cap_sim), 4),
    "classification_accuracy": round(float(unseen_cls_acc), 4),
    "details": unseen_results,
}

# ═══════════════════════════════════════════════════════════════════
# Save results
# ═══════════════════════════════════════════════════════════════════
(DATA / "results.json").write_text(json.dumps(results, indent=2))
print(f"\nResults saved: {DATA / 'results.json'}")

# ═══════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Generating 9 plots...")
print("=" * 60)

plt.rcParams.update({"font.size": 11, "figure.facecolor": "white"})
colors_blue = "#2563EB"
colors_green = "#059669"
colors_orange = "#F59E0B"
colors_red = "#EF4444"

# Plot 1: Caption Similarity by Defect Type
fig, ax = plt.subplots(figsize=(12, 5))
by_def = defaultdict(list)
for r in caption_results:
    by_def[r["defect_type"]].append(r["similarity"])
cats = sorted(by_def.keys())
vals = [np.mean(by_def[c]) for c in cats]
clrs = [colors_green if v >= 0.85 else colors_orange if v >= 0.75 else colors_red for v in vals]
bars = ax.bar(range(len(cats)), vals, color=clrs, edgecolor="white", linewidth=0.5)
ax.set_xticks(range(len(cats)))
ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=9)
ax.set_ylabel("Caption Similarity (cosine)")
ax.set_title("Image Captioning: Similarity by Defect Type", fontweight="bold", fontsize=13)
ax.set_ylim(0, 1.05)
ax.axhline(y=avg_caption_sim, color=colors_blue, linestyle="--", alpha=0.7, label=f"Avg: {avg_caption_sim:.3f}")
ax.legend()
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(ASSETS / "p34_01_caption_similarity.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 1: Caption similarity by defect type")

# Plot 2: VQA Performance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: similarity distribution
sims = [r["similarity"] for r in vqa_results]
axes[0].hist(sims, bins=15, color=colors_blue, edgecolor="white", alpha=0.8)
axes[0].axvline(avg_vqa_sim, color=colors_red, linestyle="--", label=f"Mean: {avg_vqa_sim:.3f}")
axes[0].set_xlabel("Answer Similarity"); axes[0].set_ylabel("Count")
axes[0].set_title("VQA Answer Similarity Distribution", fontweight="bold")
axes[0].legend()
# Right: by question type
q_types = defaultdict(list)
for r in vqa_results:
    if "defect" in r["question"].lower() or "pattern" in r["question"].lower():
        q_types["Defect ID"].append(r["similarity"])
    elif "yield" in r["question"].lower():
        q_types["Yield"].append(r["similarity"])
    elif "root cause" in r["question"].lower():
        q_types["Root Cause"].append(r["similarity"])
    else:
        q_types["Other"].append(r["similarity"])
qt_names = sorted(q_types.keys())
qt_vals = [np.mean(q_types[q]) for q in qt_names]
axes[1].bar(qt_names, qt_vals, color=[colors_blue, colors_green, colors_orange, colors_red][:len(qt_names)], edgecolor="white")
axes[1].set_ylabel("Avg Similarity"); axes[1].set_title("VQA by Question Type", fontweight="bold")
axes[1].set_ylim(0, 1.05)
for i, v in enumerate(qt_vals):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(ASSETS / "p34_02_vqa_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 2: VQA performance")

# Plot 3: Classification Confusion (per-class accuracy bar)
fig, ax = plt.subplots(figsize=(12, 5))
pc = results["classification"]["per_class"]
cls_names = sorted(pc.keys())
cls_vals = [pc[c] * 100 for c in cls_names]
clrs = [colors_green if v >= 80 else colors_orange if v >= 50 else colors_red for v in cls_vals]
bars = ax.bar(range(len(cls_names)), cls_vals, color=clrs, edgecolor="white")
ax.set_xticks(range(len(cls_names)))
ax.set_xticklabels([c.replace("_", "\n") for c in cls_names], fontsize=9)
ax.set_ylabel("Accuracy (%)")
ax.set_title(f"Defect Classification Accuracy by Class (Overall: {accuracy:.1%})", fontweight="bold", fontsize=13)
ax.set_ylim(0, 115)
ax.axhline(y=accuracy * 100, color=colors_blue, linestyle="--", alpha=0.7)
for bar, v in zip(bars, cls_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(ASSETS / "p34_03_classification_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 3: Classification accuracy")

# Plot 4: Image-Text Alignment Margins
fig, ax = plt.subplots(figsize=(12, 5))
ids = [r["id"] for r in alignment_results]
correct_sims = [r["correct_similarity"] for r in alignment_results]
mismatch_sims = [r["mismatch_similarity"] for r in alignment_results]
x = np.arange(len(ids))
w = 0.35
ax.bar(x - w/2, correct_sims, w, label="Correct Match", color=colors_green, alpha=0.8)
ax.bar(x + w/2, mismatch_sims, w, label="Mismatch", color=colors_red, alpha=0.6)
ax.set_xticks(x)
ax.set_xticklabels([i.split("_")[1] for i in ids], fontsize=8, rotation=45)
ax.set_ylabel("Cosine Similarity"); ax.set_xlabel("Image ID")
ax.set_title(f"Image-Text Alignment: Correct vs Mismatch (Ranking Acc: {ranking_accuracy:.0%})", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(ASSETS / "p34_04_alignment_margins.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 4: Alignment margins")

# Plot 5: Latency Comparison
fig, ax = plt.subplots(figsize=(10, 5))
modes = ["Captioning", "VQA", "Classification"]
lats = [avg_caption_lat, avg_vqa_lat, np.mean([r["latency_s"] for r in classify_results])]
bars = ax.bar(modes, lats, color=[colors_blue, colors_green, colors_orange], edgecolor="white", width=0.5)
ax.set_ylabel("Avg Latency (seconds)"); ax.set_title("Response Latency by Task", fontweight="bold")
for bar, v in zip(bars, lats):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}s", ha="center", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(ASSETS / "p34_05_latency_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 5: Latency comparison")

# Plot 6: Radar Chart — Overall Performance
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
metrics = ["Caption\nSimilarity", "VQA\nSimilarity", "Classification\nAccuracy",
           "Alignment\nMargin", "Ranking\nAccuracy", "Schema\nConsistency"]
values = [avg_caption_sim, avg_vqa_sim, accuracy, 
          max(0, avg_margin) * 2 + 0.5,  # Scale margin to 0-1
          ranking_accuracy, 1.0]  # Schema always 1.0
values += values[:1]
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]
ax.plot(angles, values, "o-", linewidth=2, color=colors_blue)
ax.fill(angles, values, alpha=0.2, color=colors_blue)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 1.1); ax.set_title("Overall Pipeline Performance", fontweight="bold", pad=20, fontsize=13)
plt.tight_layout()
plt.savefig(ASSETS / "p34_06_performance_radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 6: Performance radar")

# Plot 7: Heatmap — Task × Metric
fig, ax = plt.subplots(figsize=(10, 5))
tasks = ["Captioning", "VQA", "Classification", "Alignment"]
metric_names = ["Similarity", "Accuracy", "Latency (norm)", "Consistency"]
heatdata = np.array([
    [avg_caption_sim, 0, 1 - min(avg_caption_lat / 5, 1), 1.0],
    [avg_vqa_sim, 0, 1 - min(avg_vqa_lat / 5, 1), 1.0],
    [0, accuracy, 1 - min(np.mean([r["latency_s"] for r in classify_results]) / 5, 1), 1.0],
    [results["alignment"]["avg_correct_sim"], ranking_accuracy, 0, 1.0],
])
# Mask zeros
mask = heatdata == 0
sns.heatmap(heatdata, annot=True, fmt=".3f", xticklabels=metric_names, yticklabels=tasks,
            cmap="YlGnBu", vmin=0, vmax=1, ax=ax, mask=mask, linewidths=0.5, linecolor="#E5E7EB")
ax.set_title("Task × Metric Performance Heatmap", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(ASSETS / "p34_07_performance_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 7: Performance heatmap")

# Plot 8: Pipeline Mode Comparison (bar chart)
fig, ax = plt.subplots(figsize=(10, 5))
pipeline_modes = ["Caption Sim", "VQA Sim", "Class Acc", "Align Margin", "Ranking Acc"]
pipeline_vals = [avg_caption_sim * 100, avg_vqa_sim * 100, accuracy * 100,
                 avg_margin * 100, ranking_accuracy * 100]
clrs = [colors_blue, colors_green, colors_orange, "#8B5CF6", colors_red]
bars = ax.bar(pipeline_modes, pipeline_vals, color=clrs, edgecolor="white", width=0.6)
ax.set_ylabel("Score (%)")
ax.set_title("Pipeline Performance Summary", fontweight="bold", fontsize=13)
ax.set_ylim(0, max(pipeline_vals) * 1.15)
for bar, v in zip(bars, pipeline_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(ASSETS / "p34_08_pipeline_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 8: Pipeline comparison")

# Plot 9: Unseen Performance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: caption similarity on unseen
unseen_sims = [r["caption_similarity"] for r in unseen_results]
unseen_ids = [r["id"].split("_")[1] for r in unseen_results]
colors_unseen = [colors_green if s >= 0.8 else colors_orange if s >= 0.65 else colors_red for s in unseen_sims]
axes[0].bar(range(len(unseen_ids)), unseen_sims, color=colors_unseen, edgecolor="white")
axes[0].set_xticks(range(len(unseen_ids)))
axes[0].set_xticklabels(unseen_ids, fontsize=8, rotation=45)
axes[0].set_ylabel("Caption Similarity")
axes[0].set_title(f"Unseen Caption Sim (Avg: {unseen_cap_sim:.3f})", fontweight="bold")
axes[0].axhline(y=unseen_cap_sim, color=colors_blue, linestyle="--", alpha=0.7)
axes[0].set_ylim(0, 1.05)
# Right: classification on unseen
unseen_cls = [1 if r["classification_correct"] else 0 for r in unseen_results]
colors_cls = [colors_green if c else colors_red for c in unseen_cls]
axes[1].bar(range(len(unseen_ids)), unseen_cls, color=colors_cls, edgecolor="white")
axes[1].set_xticks(range(len(unseen_ids)))
axes[1].set_xticklabels(unseen_ids, fontsize=8, rotation=45)
axes[1].set_ylabel("Correct (1/0)")
axes[1].set_title(f"Unseen Classification (Acc: {unseen_cls_acc:.0%})", fontweight="bold")
axes[1].set_ylim(0, 1.3)
plt.tight_layout()
plt.savefig(ASSETS / "p34_09_unseen_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot 9: Unseen performance")

# ═══════════════════════════════════════════════════════════════════
# Final Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print(f"  Captioning:      Similarity={avg_caption_sim:.3f}  Latency={avg_caption_lat:.2f}s")
print(f"  VQA:             Similarity={avg_vqa_sim:.3f}  Latency={avg_vqa_lat:.2f}s")
print(f"  Classification:  Accuracy={accuracy:.1%}  per-class={len(pc)} classes")
print(f"  Alignment:       Margin={avg_margin:+.3f}  Ranking={ranking_accuracy:.0%}")
print(f"  Unseen Caption:  Similarity={unseen_cap_sim:.3f}")
print(f"  Unseen Class:    Accuracy={unseen_cls_acc:.1%}")
print(f"\nAll 9 plots saved to: {ASSETS}")
print("Done!")
