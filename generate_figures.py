"""Generate all figures for Smart Label README."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix

FIG_DIR = Path('/home/claude/figures')
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['figure.dpi'] = 110
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['font.size'] = 11

LABELS = ['very_negative', 'negative', 'neutral', 'positive', 'very_positive']
LABELS_SHORT = ['v_neg', 'neg', 'neu', 'pos', 'v_pos']

def load(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def metrics(data):
    valid = [d for d in data if d['predicted_label'] not in ('error', 'unknown')]
    correct = sum(1 for d in valid if d['true_label'] == d['predicted_label'])
    acc = correct / len(data) * 100
    y_true = [d['true_label'] for d in valid]
    y_pred = [d['predicted_label'] for d in valid]
    f1 = f1_score(y_true, y_pred, average='macro', labels=LABELS, zero_division=0)
    return acc, f1

v1 = load('/home/claude/results/v1_results.json')
v2 = load('/home/claude/results/v2_results.json')
v3 = load('/home/claude/results/v3_results.json')
v4 = load('/home/claude/results/v4_results.json')
judged_lite = load('/home/claude/results/v4_judged.json')
judged_strong = load('/home/claude/results/v4_judged_stronger.json')

# ==========================================
# Figure 1
# ==========================================
versions = ['V1\nzero-shot', 'V2\nfew-shot', 'V3\nchain-of-\nthought', 'V4\n+ confidence']
accs, f1s = [], []
for d in [v1, v2, v3, v4]:
    a, f = metrics(d)
    accs.append(a)
    f1s.append(f)

print('Metrics:', list(zip(versions, accs, f1s)))

fig, ax1 = plt.subplots(figsize=(9, 5))
x = np.arange(len(versions))
color_acc = '#2563EB'
color_f1 = '#DC2626'
ax1.plot(x, accs, marker='o', markersize=10, linewidth=2.5, color=color_acc, label='Accuracy (%)')
for i, v in enumerate(accs):
    ax1.annotate(f'{v:.0f}%', (x[i], accs[i]), textcoords='offset points', xytext=(0, 12),
                 ha='center', fontsize=10, color=color_acc, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(versions)
ax1.set_ylabel('Accuracy (%)', color=color_acc, fontsize=12)
ax1.tick_params(axis='y', labelcolor=color_acc)
ax1.set_ylim(40, 60)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(x, f1s, marker='s', markersize=9, linewidth=2.5, color=color_f1, label='Macro F1', linestyle='--')
for i, v in enumerate(f1s):
    ax2.annotate(f'{v:.3f}', (x[i], f1s[i]), textcoords='offset points', xytext=(0, -18),
                 ha='center', fontsize=10, color=color_f1, fontweight='bold')
ax2.set_ylabel('Macro F1', color=color_f1, fontsize=12)
ax2.tick_params(axis='y', labelcolor=color_f1)
ax2.set_ylim(0.42, 0.58)

plt.title('Prompt Iteration: Accuracy and Macro F1 across 4 Prompt Versions',
          fontsize=13, fontweight='bold', pad=15)
fig.tight_layout()
plt.savefig(FIG_DIR / 'fig1_prompt_iteration.png')
plt.close()
print('Saved fig1')

# ==========================================
# Figure 2
# ==========================================
def conf_mat(data):
    valid = [d for d in data if d['predicted_label'] in LABELS]
    y_true = [d['true_label'] for d in valid]
    y_pred = [d['predicted_label'] for d in valid]
    return confusion_matrix(y_true, y_pred, labels=LABELS)

cm_v1 = conf_mat(v1)
cm_v4 = conf_mat(v4)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, cm, title in [(axes[0], cm_v1, 'V1 zero-shot (acc 48%)'),
                      (axes[1], cm_v4, 'V4 CoT + confidence (acc 54%)')]:
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=20)
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(LABELS_SHORT)
    ax.set_yticklabels(LABELS_SHORT)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    for i in range(5):
        for j in range(5):
            v = cm[i, j]
            color = 'white' if v > 10 else 'black'
            ax.text(j, i, str(v), ha='center', va='center', color=color, fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle('Confusion Matrices: V1 over-amplifies extremes; V4 is more balanced',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig2_confusion_matrices.png')
plt.close()
print('Saved fig2')

# ==========================================
# Figure 3
# ==========================================
with_conf = [d for d in v4 if d.get('confidence') is not None and d['predicted_label'] in LABELS]
buckets = [(1, 4, '1-4'), (5, 6, '5-6'), (7, 8, '7-8'), (9, 10, '9-10')]
names, accs_b = [], []
for low, high, name in buckets:
    bucket = [d for d in with_conf if low <= d['confidence'] <= high]
    if bucket:
        names.append(f'{name}\n(n={len(bucket)})')
        accs_b.append(sum(1 for d in bucket if d['true_label'] == d['predicted_label']) / len(bucket) * 100)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(names))
colors = ['#7C3AED', '#9CA3AF', '#9CA3AF', '#10B981']
bars = ax.bar(x, accs_b, color=colors, edgecolor='black', linewidth=1.2)
ax.axhline(y=54, color='red', linestyle='--', alpha=0.7, label='Overall accuracy (54%)')

for i, (b, v) in enumerate(zip(bars, accs_b)):
    ax.annotate(f'{v:.0f}%', xy=(b.get_x() + b.get_width()/2, v),
                xytext=(0, 5), textcoords='offset points',
                ha='center', fontsize=11, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_xlabel('Confidence range', fontsize=12)
ax.set_ylim(0, 90)
ax.set_title('Confidence Calibration: Non-monotonic - middle range is least informative',
             fontsize=12, fontweight='bold', pad=15)
ax.legend(loc='upper left')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig3_confidence_calibration.png')
plt.close()
print('Saved fig3')

# ==========================================
# Figure 4
# ==========================================
def judge_breakdown(data):
    approve = [d for d in data if d.get('verdict') == 'approve']
    reject = [d for d in data if d.get('verdict') == 'reject']
    uncertain = [d for d in data if d.get('verdict') == 'uncertain']
    return approve, reject, uncertain

def acc_pct(items, key1, key2):
    if not items:
        return 0
    return sum(1 for d in items if d.get(key1) == d.get(key2)) / len(items) * 100

ap_l, rj_l, un_l = judge_breakdown(judged_lite)
ap_s, rj_s, un_s = judge_breakdown(judged_strong)

approve_orig_lite = acc_pct(ap_l, 'true_label', 'predicted_label')
reject_orig_lite = acc_pct(rj_l, 'true_label', 'predicted_label')
reject_judge_lite = acc_pct(rj_l, 'true_label', 'suggested_label')

approve_orig_strong = acc_pct(ap_s, 'true_label', 'predicted_label')
reject_orig_strong = acc_pct(rj_s, 'true_label', 'predicted_label')
reject_judge_strong = acc_pct(rj_s, 'true_label', 'suggested_label')

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
categories = ['APPROVE bucket\n(labeler accuracy)',
              'REJECT bucket\n(labeler accuracy)',
              "REJECT bucket\n(judge's replacement)"]

lite_vals = [approve_orig_lite, reject_orig_lite, reject_judge_lite]
strong_vals = [approve_orig_strong, reject_orig_strong, reject_judge_strong]

x = np.arange(3)
width = 0.6

for ax, vals, title, n_a, n_r, color_top in [
    (axes[0], lite_vals, 'Lite Judge (Gemini Flash Lite)', len(ap_l), len(rj_l), '#2563EB'),
    (axes[1], strong_vals, 'Strong Judge (Gemini Flash)', len(ap_s), len(rj_s), '#9333EA'),
]:
    bar_colors = [color_top, '#FBBF24', '#DC2626']
    bars = ax.bar(x, vals, width, color=bar_colors, edgecolor='black', linewidth=1.2)
    for b, v in zip(bars, vals):
        ax.annotate(f'{v:.0f}%', xy=(b.get_x() + b.get_width()/2, v),
                    xytext=(0, 5), textcoords='offset points',
                    ha='center', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 80)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title(f'{title}\nAPPROVE: {n_a}/100   REJECT: {n_r}/100',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=54, color='gray', linestyle='--', alpha=0.6)
    ax.text(2.4, 55, 'V4 alone (54%)', fontsize=9, color='gray')

plt.suptitle('Judge System Effectiveness: REJECT replacements are LESS accurate than originals',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig4_judge_effectiveness.png')
plt.close()
print('Saved fig4')

print('\nAll figures saved to', FIG_DIR)
