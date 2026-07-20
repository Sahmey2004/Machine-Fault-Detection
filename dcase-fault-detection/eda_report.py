"""
Run this in your dcase-fault-detection project folder.
Generates a complete EDA report as PNG charts saved to eda_charts/

Fixes applied vs original paste:
  1. Added `import librosa.display` — required for specshow in librosa ≥ 0.9
  2. Machine-ID parser: `split('_')` breaks 'id_00' into ['id','00']; fixed with re.search
"""

import os, glob, re
import numpy as np
import pandas as pd
import librosa
import librosa.display                        # FIX 1: explicit submodule import
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm

os.makedirs('eda_charts', exist_ok=True)

DATA_DIR = 'dc2020task2'
MACHINES = ['fan', 'pump']

# ── CHART 1: CLASS IMBALANCE ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('EDA: Class Distribution per Machine Type', fontsize=14, fontweight='bold')

for ax, machine in zip(axes, MACHINES):
    train        = glob.glob(f'{DATA_DIR}/{machine}/train/*.wav')
    test_normal  = glob.glob(f'{DATA_DIR}/{machine}/test/normal_*.wav')
    test_anomaly = glob.glob(f'{DATA_DIR}/{machine}/test/anomaly_*.wav')
    counts = {'Train\n(Normal)': len(train),
              'Test\n(Normal)':  len(test_normal),
              'Test\n(Anomaly)': len(test_anomaly)}
    bars = ax.bar(counts.keys(), counts.values(),
                  color=['#2196F3', '#4CAF50', '#F44336'], edgecolor='black')
    for bar, v in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(v), ha='center', fontweight='bold', fontsize=11)
    ratio = len(test_normal) / max(len(test_anomaly), 1)
    ax.set_title(f'{machine.upper()} — Ratio: {ratio:.1f}:1 (Normal:Anomaly)', fontsize=11)
    ax.set_ylabel('Number of Audio Clips')
    ax.set_ylim(0, max(counts.values()) * 1.15)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('eda_charts/01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('Chart 1 saved')

# ── CHART 2: SAMPLE WAVEFORMS ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
fig.suptitle('EDA: Sample Audio Waveforms — Normal vs Anomaly', fontsize=13, fontweight='bold')

for row, machine in enumerate(MACHINES):
    normal_file  = sorted(glob.glob(f'{DATA_DIR}/{machine}/test/normal_*.wav'))[0]
    anomaly_file = sorted(glob.glob(f'{DATA_DIR}/{machine}/test/anomaly_*.wav'))[0]
    for col, (fpath, label, color) in enumerate([
        (normal_file,  'NORMAL',  '#2196F3'),
        (anomaly_file, 'ANOMALY', '#F44336'),
    ]):
        y, sr = librosa.load(fpath, sr=16000, duration=10)
        t = np.linspace(0, len(y) / sr, len(y))
        axes[row][col].plot(t, y, color=color, alpha=0.7, linewidth=0.5)
        axes[row][col].set_title(f'{machine.upper()} — {label}',
                                  fontweight='bold', color=color)
        axes[row][col].set_xlabel('Time (seconds)')
        axes[row][col].set_ylabel('Amplitude')
        axes[row][col].axhline(0, color='black', linewidth=0.5)
        rms = np.sqrt(np.mean(y ** 2))
        axes[row][col].text(0.02, 0.95, f'RMS Energy: {rms:.4f}',
                             transform=axes[row][col].transAxes,
                             fontsize=9, verticalalignment='top',
                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('eda_charts/02_sample_waveforms.png', dpi=150, bbox_inches='tight')
plt.close()
print('Chart 2 saved')

# ── CHART 3: MEL SPECTROGRAMS ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle(
    'EDA: Mel Spectrograms — Normal vs Anomaly\n'
    '(How the machine sounds over time across frequencies)',
    fontsize=12, fontweight='bold'
)

for row, machine in enumerate(MACHINES):
    normal_file  = sorted(glob.glob(f'{DATA_DIR}/{machine}/test/normal_*.wav'))[0]
    anomaly_file = sorted(glob.glob(f'{DATA_DIR}/{machine}/test/anomaly_*.wav'))[0]
    for col, (fpath, label) in enumerate([(normal_file, 'NORMAL'), (anomaly_file, 'ANOMALY')]):
        y, sr = librosa.load(fpath, sr=16000, duration=10)
        S    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img  = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel',
                                         ax=axes[row][col], cmap='magma')
        axes[row][col].set_title(f'{machine.upper()} — {label}', fontweight='bold')
        fig.colorbar(img, ax=axes[row][col], format='%+2.0f dB')

plt.tight_layout()
plt.savefig('eda_charts/03_mel_spectrograms.png', dpi=150, bbox_inches='tight')
plt.close()
print('Chart 3 saved')

# ── RMS EXTRACTION ────────────────────────────────────────────────────────────
print('Extracting RMS features for EDA (this may take a few minutes)...')

def get_rms(fpath):
    y, sr = librosa.load(fpath, sr=16000, duration=10)
    return float(np.sqrt(np.mean(y ** 2)))

def parse_mid(fname):                                         # FIX 2: regex avoids split('_') bug
    m = re.search(r'id_\d+', fname)
    return m.group(0) if m else 'unknown'

records = []
for machine in MACHINES:
    for split in ['train', 'test']:
        for fpath in tqdm(sorted(glob.glob(f'{DATA_DIR}/{machine}/{split}/*.wav')),
                          desc=f'{machine}/{split}'):
            fname = os.path.basename(fpath)
            label = 0 if fname.startswith('normal') else 1
            records.append({
                'machine':    machine,
                'split':      split,
                'label':      label,
                'machine_id': parse_mid(fname),
                'rms':        get_rms(fpath),
            })

df = pd.DataFrame(records)
df['condition'] = df['label'].map({0: 'Normal', 1: 'Anomaly'})
df.to_csv('eda_features.csv', index=False)
print('RMS features extracted')

# ── CHART 4 (script's Chart 5): RMS VIOLIN PLOT ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle(
    'EDA: RMS Energy Distribution — Normal vs Anomaly\n'
    '(The single most important model feature)',
    fontsize=12, fontweight='bold'
)

for ax, machine in zip(axes, MACHINES):
    mdf = df[(df['machine'] == machine) & (df['split'] == 'test')]
    sns.violinplot(data=mdf, x='condition', y='rms', ax=ax,
                   palette={'Normal': '#2196F3', 'Anomaly': '#F44336'},
                   inner='box', cut=0)
    ax.set_title(f'{machine.upper()} — RMS Energy', fontweight='bold', fontsize=12)
    ax.set_xlabel('Machine Condition')
    ax.set_ylabel('RMS Energy (Loudness)')
    ax.grid(axis='y', alpha=0.3)
    for i, cond in enumerate(['Normal', 'Anomaly']):
        mean_val = mdf[mdf['condition'] == cond]['rms'].mean()
        ax.text(i, mean_val, f'μ={mean_val:.4f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_charts/04_rms_violin.png', dpi=150, bbox_inches='tight')
plt.close()
print('Chart 4 saved')

# ── CHART 5 (script's Chart 6): RMS BY MACHINE ID ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    'EDA: RMS Energy by Machine ID — Does Each Unit Sound Different?\n'
    '(Explains the cross-machine generalisation challenge)',
    fontsize=11, fontweight='bold'
)

for ax, machine in zip(axes, MACHINES):
    mdf = df[(df['machine'] == machine) & (df['split'] == 'test')]
    sns.boxplot(data=mdf, x='machine_id', y='rms', hue='condition',
                palette={'Normal': '#2196F3', 'Anomaly': '#F44336'}, ax=ax)
    ax.set_title(f'{machine.upper()} — RMS by Machine Unit', fontweight='bold')
    ax.set_xlabel('Machine ID')
    ax.set_ylabel('RMS Energy')
    ax.legend(title='Condition')
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('eda_charts/05_rms_by_machine_id.png', dpi=150, bbox_inches='tight')
plt.close()
print('Chart 5 saved')

print('\nAll EDA charts saved to eda_charts/')
print('Files:', sorted(os.listdir('eda_charts')))
