"""Phase 10G: final system architecture figure (drawn from the registry and code structure; no results)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
import textwrap
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'phase10_final_system_architecture.png'
INK, MUTED, EDGE = '#1F2933', '#52606D', '#9AA5B1'
FILL = {'data': '#E3F2FD', 'proc': '#E8F5E9', 'model': '#FFF3E0', 'app': '#F3E5F5', 'no': '#FDECEA'}
fig, ax = plt.subplots(figsize=(13, 15.5), dpi=150); ax.set_xlim(0, 13); ax.set_ylim(0.6, 15.5); ax.axis('off')
def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=FILL[kind], ec=EDGE, lw=1.2))
    ax.text(x + w / 2, y + h - 0.27, title, ha='center', va='top', fontsize=11.5, weight='bold', color=INK)
    if body: ax.text(x + w / 2, y + h - 0.55, textwrap.fill(body, 92), ha='center', va='top', fontsize=8.4, color=MUTED, linespacing=1.3)
def arrow(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3, mutation_scale=14))
ax.text(6.5, 15.25, 'Intelligent Robot Health Monitoring System: final architecture', ha='center', fontsize=15, weight='bold', color=INK)
ax.text(6.5, 14.88, 'Offline analysis of recorded robot sensor data. No live robot connection.', ha='center', fontsize=10, color=MUTED)
# datasets row
names = ['UCI Robot\nExecution\nFailures', 'Handover\nFailure\nDetection', 'UR3\nCobotOps', 'voraus-AD', 'KUKA LWR4+\ncollisions', 'AURSAD', 'ME-AD']
w, gap, x0, y = 1.62, 0.18, 0.25, 13.1
for i, n in enumerate(names):
    box(x0 + i * (w + gap), y, w, 1.35, '', '', 'data'); ax.text(x0 + i * (w + gap) + w / 2, y + 0.68, n, ha='center', va='center', fontsize=9, color=INK, weight='bold')
ax.text(6.5, 14.6, 'Seven public recorded datasets (registry: data/metadata/dataset_registry.json)', ha='center', fontsize=9, color=MUTED, style='italic')
for i in range(7): arrow(x0 + i * (w + gap) + w / 2, 13.1, 4.675, 12.62)
stages = [
    ('Dataset inspection and validation', 'download checks, SHA-256 checksums, duplicate and label-conflict audits (e.g. AURSAD 964 duplicate recordings)', 'proc'),
    ('Preprocessing', 'per-dataset readers, resampling (Handover 100 Hz), windowing, unit handling', 'proc'),
    ('Feature extraction', 'statistical, physics-informed and wrench-signal features (39 to 650 per task)', 'proc'),
    ('Leakage-aware splitting and evaluation design', 'group-aware nested CV (UCI), locked trial-level test sets, unseen-setting and unseen-operation splits', 'proc'),
    ('Model training and evaluation', 'classical ML: Random Forest, Extra Trees, Gradient Boosting, Hist Gradient Boosting, Logistic Regression; Isolation Forest (One-Class SVM and Mahalanobis as comparisons); frozen models with SHA-256 checksums', 'model'),
    ('Failure classification   |   Anomaly detection', '11 classification tasks   |   6 anomaly tasks + 4 embedded UCI detectors', 'model'),
    ('Explainable AI', 'permutation, tree and TreeSHAP importance where computed; local occlusion; otherwise labelled NOT EVALUATED', 'model'),
    ('Prediction interface', 'MultiDatasetPredictionInterface and dashboard services: input validation, model SHA-256 check, explicit REJECTED / UNSUPPORTED INPUT status', 'app'),
    ('Streamlit dashboard (12 pages)', 'classification, health status, anomaly, experimental UCI severity index, XAI, performance, cross-robot, data views', 'app'),
    ('Prediction history and export', 'per-session history, CSV / TXT / PDF reports with limitations', 'app'),
]
bx, bw, bh, top, step = 0.6, 9.0 - 0.6 - 0.25, 1.05, 11.45, 1.18
for i, (t, b, k) in enumerate(stages):
    yy = top - i * step; box(bx, yy, bw, bh, t, b, k)
    if i: arrow(bx + bw / 2, yy + step, bx + bw / 2, yy + bh)
arrow(4.675, 12.62, bx + bw / 2, top + bh)
# not included panel
box(9.0, 4.6, 3.75, 5.3, 'Not part of this system', '', 'no')
items = ['live robot connection or streaming', 'future-failure forecasting', 'remaining useful life (RUL)', 'validated health score', 'severity as physical damage\n(severity index is experimental,\nUCI only)', 'demonstrated cross-robot\ngeneralisation']
yy = 9.2
for it in items:
    ax.text(9.25, yy, '✕', fontsize=11, color='#B42318', va='top', weight='bold'); ax.text(9.6, yy, it, fontsize=9.3, color=INK, va='top'); yy -= 0.52 + 0.3 * it.count('\n')
# legend
for i, (k, lab) in enumerate([('data', 'Data'), ('proc', 'Data processing'), ('model', 'Models and analysis'), ('app', 'Application')]):
    ax.add_patch(FancyBboxPatch((9.1, 3.2 - i * 0.45), 0.35, 0.28, boxstyle='round,pad=0.01', fc=FILL[k], ec=EDGE)); ax.text(9.6, 3.34 - i * 0.45, lab, va='center', fontsize=9.3, color=INK)
fig.savefig(OUT, bbox_inches='tight', facecolor='white'); print(OUT)
