"""Generate synthetic semiconductor wafer maps and defect images for P34."""
import json, os, random, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path

random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
IMG_DIR = DATA / "images"
IMG_DIR.mkdir(exist_ok=True)

DEFECT_TYPES = [
    "center_cluster", "edge_ring", "scratch", "random_scatter",
    "zone_failure", "radial_pattern", "clean", "half_moon",
]
PRODUCT_FAMILIES = ["Phoenix-7nm", "Granite-5nm", "Strix-14nm", "Hawk-5nm", "Rembrandt-7nm"]
FAB_LINES = ["FAB-A", "FAB-B", "FAB-C"]
TEST_STAGES = ["Wafer Sort", "Final Test", "Burn-In", "Incoming Inspection"]

ROOT_CAUSES = {
    "center_cluster": "Photolithography focus issues or CMP non-uniformity at wafer center.",
    "edge_ring": "Edge exclusion zone contamination or spin-coat thickness variation.",
    "scratch": "Mechanical damage during wafer handling or transport robot misalignment.",
    "random_scatter": "Particle contamination in cleanroom environment.",
    "zone_failure": "Reticle damage, stepper alignment failure, or localized equipment malfunction.",
    "radial_pattern": "Spin-process issues or chuck contamination with rotational symmetry.",
    "half_moon": "Partial wafer exposure to contaminant or edge chipping.",
    "clean": "No significant defect. Minimal random fallout within acceptable limits.",
}

PCB_DEFECTS = ["solder_bridge", "missing_component", "tombstone", "cold_solder", "trace_crack", "no_defect"]
PCB_CAPTIONS = {
    "solder_bridge": "PCB inspection showing a solder bridge defect — two adjacent pads connected by excess solder creating an unintended short circuit, typically from excessive solder paste or insufficient pad spacing.",
    "missing_component": "PCB inspection with a missing component — an SMD footprint is empty where a part should be, indicating pick-and-place failure or component reel exhaustion.",
    "tombstone": "PCB inspection showing a tombstoned component — one end of an SMD part lifted off the pad during reflow, caused by uneven thermal profiles or pad size mismatch.",
    "cold_solder": "PCB inspection with a cold solder joint — the connection appears dull and grainy rather than smooth, indicating insufficient heat during soldering.",
    "trace_crack": "PCB inspection showing a trace crack — a copper trace is broken with a visible gap, caused by mechanical stress or thermal cycling.",
    "no_defect": "PCB inspection showing a clean board — all components properly placed, solder joints smooth, traces intact. Board passes visual inspection.",
}


def make_wafer_caption(defect_type, product, stats, fab, stage):
    templates = {
        "center_cluster": f"Wafer map for {product} showing a center cluster defect pattern. Defective dies concentrated at center, indicating potential photolithography focus issues. Yield: {stats['yield_pct']}% ({stats['good_dies']}/{stats['total_dies']} dies). {fab}, {stage}.",
        "edge_ring": f"Wafer map for {product} with edge ring defect pattern. Failing dies along wafer periphery suggesting edge contamination. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "scratch": f"Wafer map for {product} displaying a linear scratch defect from mechanical handling damage. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "random_scatter": f"Wafer map for {product} with random scatter — defects distributed uniformly suggesting particle contamination. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "zone_failure": f"Wafer map for {product} showing quadrant zone failure from possible reticle damage. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "radial_pattern": f"Wafer map for {product} with radial spoke pattern from spin-process issues. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "clean": f"Clean wafer map for {product} with excellent yield and minimal fallout. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
        "half_moon": f"Wafer map for {product} with half-moon edge defect from partial contaminant exposure. Yield: {stats['yield_pct']}%. {fab}, {stage}.",
    }
    return templates.get(defect_type, f"Wafer map for {product}. Yield: {stats['yield_pct']}%.")


def generate_wafer_map(defect_type, wafer_id, product, fab, stage, save_path):
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), facecolor="white")
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k-", linewidth=2)
    ax.fill(np.cos(theta), np.sin(theta), color="#e8f0fe", alpha=0.3)
    na = np.pi / 2
    ax.plot([0.95 * np.cos(na - 0.05), np.cos(na), 0.95 * np.cos(na + 0.05)],
            [0.95 * np.sin(na - 0.05), 0.9 * np.sin(na), 0.95 * np.sin(na + 0.05)], "k-", linewidth=2)

    die_size = 0.08
    good_dies, bad_dies = [], []
    scratch_angle = random.uniform(0, np.pi)

    for x in np.arange(-0.95, 0.96, die_size):
        for y in np.arange(-0.95, 0.96, die_size):
            if x**2 + y**2 > 0.92:
                continue
            is_bad = False
            if defect_type == "center_cluster":
                d2 = x**2 + y**2
                is_bad = (d2 < 0.15 and random.random() < 0.7) or (d2 < 0.3 and random.random() < 0.2)
            elif defect_type == "edge_ring":
                is_bad = math.sqrt(x**2 + y**2) > 0.75 and random.random() < 0.6
            elif defect_type == "scratch":
                is_bad = abs(x * math.sin(scratch_angle) - y * math.cos(scratch_angle)) < 0.06 and random.random() < 0.65
            elif defect_type == "random_scatter":
                is_bad = random.random() < 0.12
            elif defect_type == "zone_failure":
                is_bad = x > 0 and y > 0 and random.random() < 0.55
            elif defect_type == "radial_pattern":
                is_bad = (math.atan2(y, x) % (np.pi / 3)) < 0.1 and random.random() < 0.5
            elif defect_type == "clean":
                is_bad = random.random() < 0.02
            elif defect_type == "half_moon":
                is_bad = x < -0.3 and x**2 + y**2 > 0.5 and random.random() < 0.6
            (bad_dies if is_bad else good_dies).append((x, y))

    ds = die_size * 0.85
    for x, y in good_dies:
        ax.add_patch(plt.Rectangle((x - ds / 2, y - ds / 2), ds, ds,
                                    facecolor="#4CAF50", edgecolor="#388E3C", linewidth=0.3, alpha=0.7))
    for x, y in bad_dies:
        ax.add_patch(plt.Rectangle((x - ds / 2, y - ds / 2), ds, ds,
                                    facecolor="#F44336", edgecolor="#D32F2F", linewidth=0.3, alpha=0.8))

    total = len(good_dies) + len(bad_dies)
    yld = len(good_dies) / total * 100 if total else 0
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
    ax.set_title(f"{product} | {wafer_id} | {defect_type.replace('_', ' ').title()}\n"
                 f"Yield: {yld:.1f}% ({len(good_dies)}/{total}) | {fab} | {stage}",
                 fontsize=10, fontweight="bold", pad=10)
    ax.axis("off"); plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close()
    return {"total_dies": total, "good_dies": len(good_dies), "bad_dies": len(bad_dies), "yield_pct": round(yld, 2)}


def generate_pcb_defect(defect_name, img_id, save_path):
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), facecolor="white")
    ax.set_facecolor("#1a5c2a")
    for i in range(8):
        ax.plot([0.05, 0.95], [0.1 + i * 0.1] * 2, color="#c0a050", linewidth=2, alpha=0.8)
    for i in range(6):
        ax.plot([0.15 + i * 0.14] * 2, [0.05, 0.95], color="#c0a050", linewidth=1.5, alpha=0.6)
    for px, py in [(0.2 + i * 0.15, 0.2 + j * 0.15) for i in range(5) for j in range(5)]:
        ax.add_patch(Circle((px, py), 0.02, facecolor="#ffd700", edgecolor="#b8860b", linewidth=1))

    if defect_name == "solder_bridge":
        ax.plot([0.35, 0.50], [0.35, 0.35], color="#c0c0c0", linewidth=6, alpha=0.9)
        ax.text(0.425, 0.38, "BRIDGE", fontsize=8, ha="center", color="red", fontweight="bold")
    elif defect_name == "missing_component":
        ax.add_patch(plt.Rectangle((0.45, 0.55), 0.12, 0.08, facecolor="#1a5c2a", edgecolor="red", linewidth=2, linestyle="--"))
        ax.text(0.51, 0.59, "MISSING", fontsize=7, ha="center", color="red", fontweight="bold")
    elif defect_name == "tombstone":
        ax.add_patch(plt.Rectangle((0.3, 0.65), 0.08, 0.04, facecolor="#333", edgecolor="#666", linewidth=1, angle=25))
        ax.annotate("TOMBSTONE", xy=(0.34, 0.67), fontsize=7, color="red", fontweight="bold")
    elif defect_name == "cold_solder":
        ax.add_patch(Circle((0.65, 0.5), 0.025, facecolor="#909090", edgecolor="#505050", linewidth=2))
        ax.annotate("COLD JOINT", xy=(0.65, 0.54), fontsize=7, ha="center", color="yellow", fontweight="bold")
    elif defect_name == "trace_crack":
        ax.plot([0.2, 0.38], [0.5, 0.5], color="#c0a050", linewidth=2)
        ax.plot([0.42, 0.6], [0.5, 0.5], color="#c0a050", linewidth=2)
        ax.text(0.4, 0.53, "CRACK", fontsize=7, ha="center", color="red", fontweight="bold")

    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title(f"PCB Inspection | {img_id} | {defect_name.replace('_', ' ').title()}", fontsize=10, fontweight="bold")
    ax.axis("off"); plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()


# ═══════════════════════════════════════════════════════════════════
# Generate all images
# ═══════════════════════════════════════════════════════════════════
dataset = []

print("Generating 40 wafer map images...")
for idx in range(40):
    dt = DEFECT_TYPES[idx % len(DEFECT_TYPES)]
    product = random.choice(PRODUCT_FAMILIES)
    fab = random.choice(FAB_LINES)
    stage = random.choice(TEST_STAGES)
    wid = f"WFR-{2024000 + idx:07d}"
    fname = f"wafer_{idx:03d}_{dt}.png"
    stats = generate_wafer_map(dt, wid, product, fab, stage, IMG_DIR / fname)
    dataset.append({
        "id": f"img_{idx:03d}", "type": "wafer_map", "filename": fname,
        "defect_type": dt, "product": product, "fab_line": fab,
        "test_stage": stage, "wafer_id": wid, "stats": stats,
        "ground_truth_caption": make_wafer_caption(dt, product, stats, fab, stage),
    })

print("Generating 12 PCB defect images...")
for idx in range(12):
    defect = PCB_DEFECTS[idx % len(PCB_DEFECTS)]
    img_id = f"PCB-{5000 + idx:05d}"
    fname = f"pcb_{idx:03d}_{defect}.png"
    generate_pcb_defect(defect, img_id, IMG_DIR / fname)
    dataset.append({
        "id": f"img_{40 + idx:03d}", "type": "pcb_inspection", "filename": fname,
        "defect_type": defect, "product": f"Board-Rev{random.choice(['A', 'B', 'C'])}",
        "ground_truth_caption": PCB_CAPTIONS[defect],
    })

# VQA pairs (first 30 wafer maps)
vqa_pairs = []
for rec in dataset[:30]:
    if rec["defect_type"] == "clean":
        qs = [
            {"question": "Does this wafer have any defects?", "answer": "No, this is a clean wafer with minimal defect fallout."},
            {"question": "What is the approximate yield?", "answer": f"The yield is approximately {rec['stats']['yield_pct']}%."},
        ]
    else:
        qs = [
            {"question": "What type of defect pattern is visible on this wafer?",
             "answer": f"The wafer shows a {rec['defect_type'].replace('_', ' ')} defect pattern."},
            {"question": "What is the yield of this wafer?",
             "answer": f"The yield is {rec['stats']['yield_pct']}% ({rec['stats']['good_dies']} good out of {rec['stats']['total_dies']} total dies)."},
            {"question": "What could be the root cause of this defect?",
             "answer": ROOT_CAUSES[rec["defect_type"]]},
        ]
    vqa_pairs.append({"image_id": rec["id"], "filename": rec["filename"], "questions": qs})

(DATA / "dataset.json").write_text(json.dumps(dataset, indent=2))
(DATA / "vqa_pairs.json").write_text(json.dumps(vqa_pairs, indent=2))

w = sum(1 for r in dataset if r["type"] == "wafer_map")
p = sum(1 for r in dataset if r["type"] == "pcb_inspection")
print(f"\nGenerated {w} wafer maps + {p} PCB images = {w + p} total")
print(f"VQA: {len(vqa_pairs)} images, {sum(len(v['questions']) for v in vqa_pairs)} questions")
print(f"Saved: {DATA / 'dataset.json'}")
print("Done!")
