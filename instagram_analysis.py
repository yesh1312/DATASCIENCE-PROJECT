import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (confusion_matrix, classification_report,
                              accuracy_score, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. SYNTHETIC INSTAGRAM DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n = 500

post_types = np.random.choice(['Reel', 'Photo', 'Carousel', 'Story'], n,
                               p=[0.35, 0.30, 0.25, 0.10])

followers   = np.random.randint(1000, 500000, n)
likes       = (followers * np.random.uniform(0.02, 0.15, n) *
               (1 + (post_types == 'Reel') * 0.5)).astype(int)
comments    = (likes * np.random.uniform(0.01, 0.08, n)).astype(int)
shares      = (likes * np.random.uniform(0.005, 0.04, n)).astype(int)
saves       = (likes * np.random.uniform(0.01, 0.06, n)).astype(int)
reach       = (followers * np.random.uniform(0.3, 1.2, n)).astype(int)
impressions = (reach  * np.random.uniform(1.0, 2.5, n)).astype(int)
hashtags    = np.random.randint(0, 31, n)
hour_posted = np.random.randint(0, 24, n)

engagement_rate = (likes + comments + shares + saves) / followers * 100

def label_engagement(er):
    if er < 2:   return 'Low'
    elif er < 6: return 'Medium'
    else:        return 'High'

engagement_label = [label_engagement(e) for e in engagement_rate]

df = pd.DataFrame({
    'post_type':       post_types,
    'followers':       followers,
    'likes':           likes,
    'comments':        comments,
    'shares':          shares,
    'saves':           saves,
    'reach':           reach,
    'impressions':     impressions,
    'hashtags':        hashtags,
    'hour_posted':     hour_posted,
    'engagement_rate': engagement_rate,
    'engagement_label': engagement_label
})

print("Dataset Shape:", df.shape)
print(df['engagement_label'].value_counts())
print(df.describe().round(2))

# ─────────────────────────────────────────────
# 2. MODEL TRAINING
# ─────────────────────────────────────────────
le   = LabelEncoder()
X    = df[['followers','likes','comments','shares','saves',
           'reach','impressions','hashtags','hour_posted']]
y    = le.fit_transform(df['engagement_label'])   # 0=High,1=Low,2=Medium

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                     random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ─────────────────────────────────────────────
# 3.  COLOUR PALETTE
# ─────────────────────────────────────────────
PINK      = '#E1306C'
PURPLE    = '#833AB4'
ORANGE    = '#F77737'
BLUE      = '#405DE6'
YELLOW    = '#FCAF45'
BG        = '#0D0D0D'
CARD_BG   = '#1A1A2E'
TEXT      = '#FFFFFF'
LIGHT     = '#CCCCCC'

eng_colors = {'High': '#00D4AA', 'Medium': YELLOW, 'Low': '#FF4B5C'}

# ─────────────────────────────────────────────
# 4.  FIGURE LAYOUT
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(22, 30), facecolor=BG)
fig.suptitle('Instagram Engagement Analysis\nRandom Forest Model — Full Dashboard',
             fontsize=22, fontweight='bold', color=TEXT, y=0.98)

gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.50, wspace=0.38)

ax_cm      = fig.add_subplot(gs[0, 0])    # Confusion Matrix
ax_feat    = fig.add_subplot(gs[0, 1])    # Feature Importance (bar)
ax_bar     = fig.add_subplot(gs[0, 2])    # Avg Engagement by Post Type (bar)
ax_scatter = fig.add_subplot(gs[1, 0:2])  # Scatter: Likes vs Engagement Rate
ax_scatter2= fig.add_subplot(gs[1, 2])    # Scatter: Reach vs Impressions
ax_box     = fig.add_subplot(gs[2, 0])    # Box: Engagement Rate by Post Type
ax_dist    = fig.add_subplot(gs[2, 1])    # Dist: Engagement Rate
ax_hash    = fig.add_subplot(gs[2, 2])    # Hashtags vs Engagement (scatter)
ax_pie     = fig.add_subplot(gs[3, 0])    # Pie: Label Distribution
ax_heatmap = fig.add_subplot(gs[3, 1:3]) # Heatmap: Correlation

def style_ax(ax, title=''):
    ax.set_facecolor(CARD_BG)
    ax.spines[['top','right','left','bottom']].set_color('#333355')
    ax.tick_params(colors=LIGHT, labelsize=8)
    ax.xaxis.label.set_color(LIGHT)
    ax.yaxis.label.set_color(LIGHT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, fontweight='bold', pad=8)

# ── CONFUSION MATRIX ──────────────────────────
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax_cm, colorbar=False, cmap='RdPu')
ax_cm.set_facecolor(CARD_BG)
ax_cm.set_title(f'Confusion Matrix\n(Accuracy {acc:.1%})', color=TEXT,
                fontsize=10, fontweight='bold', pad=8)
ax_cm.tick_params(colors=LIGHT, labelsize=8)
ax_cm.xaxis.label.set_color(LIGHT)
ax_cm.yaxis.label.set_color(LIGHT)

# ── FEATURE IMPORTANCE ────────────────────────
fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values()
colors_fi = [PINK if v >= fi.median() else PURPLE for v in fi]
fi.plot(kind='barh', ax=ax_feat, color=colors_fi)
style_ax(ax_feat, 'Feature Importance\n(Random Forest)')
ax_feat.set_xlabel('Importance Score')

# ── AVG ENGAGEMENT RATE BY POST TYPE ──────────
avg_eng = df.groupby('post_type')['engagement_rate'].mean().sort_values(ascending=False)
bars = ax_bar.bar(avg_eng.index, avg_eng.values,
                  color=[PINK, ORANGE, YELLOW, PURPLE][:len(avg_eng)], width=0.5)
for b in bars:
    ax_bar.text(b.get_x()+b.get_width()/2, b.get_height()+0.05,
                f'{b.get_height():.2f}%', ha='center', va='bottom',
                color=TEXT, fontsize=7.5, fontweight='bold')
style_ax(ax_bar, 'Avg Engagement Rate\nby Post Type')
ax_bar.set_ylabel('Engagement Rate (%)')
ax_bar.set_xlabel('Post Type')

# ── SCATTER: LIKES vs ENGAGEMENT RATE ─────────
for label, grp in df.groupby('engagement_label'):
    ax_scatter.scatter(grp['likes'], grp['engagement_rate'],
                       c=eng_colors[label], label=label, alpha=0.55, s=22, edgecolors='none')
style_ax(ax_scatter, 'Likes vs Engagement Rate  (coloured by Engagement Level)')
ax_scatter.set_xlabel('Likes')
ax_scatter.set_ylabel('Engagement Rate (%)')
ax_scatter.legend(title='Engagement', facecolor=CARD_BG, labelcolor=TEXT,
                  title_fontsize=8, fontsize=7)

# ── SCATTER: REACH vs IMPRESSIONS ─────────────
ax_scatter2.scatter(df['reach'], df['impressions'], c=BLUE, alpha=0.35, s=16, edgecolors='none')
m, b2 = np.polyfit(df['reach'], df['impressions'], 1)
xline = np.linspace(df['reach'].min(), df['reach'].max(), 200)
ax_scatter2.plot(xline, m*xline+b2, color=PINK, linewidth=1.5, label='Trend')
style_ax(ax_scatter2, 'Reach vs Impressions')
ax_scatter2.set_xlabel('Reach')
ax_scatter2.set_ylabel('Impressions')
ax_scatter2.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)

# ── BOX: ENGAGEMENT RATE by POST TYPE ─────────
data_box = [df[df['post_type']==pt]['engagement_rate'].values
            for pt in ['Reel','Photo','Carousel','Story']]
bp = ax_box.boxplot(data_box, labels=['Reel','Photo','Carousel','Story'],
                    patch_artist=True, notch=False,
                    medianprops=dict(color=TEXT, linewidth=1.5))
box_pal = [PINK, ORANGE, YELLOW, PURPLE]
for patch, color in zip(bp['boxes'], box_pal):
    patch.set_facecolor(color); patch.set_alpha(0.7)
style_ax(ax_box, 'Engagement Rate Distribution\nby Post Type')
ax_box.set_ylabel('Engagement Rate (%)')
ax_box.set_xlabel('Post Type')

# ── DIST: ENGAGEMENT RATE ─────────────────────
for label, grp in df.groupby('engagement_label'):
    ax_dist.hist(grp['engagement_rate'], bins=25, alpha=0.55,
                 color=eng_colors[label], label=label, edgecolor='none')
style_ax(ax_dist, 'Engagement Rate Distribution')
ax_dist.set_xlabel('Engagement Rate (%)')
ax_dist.set_ylabel('Count')
ax_dist.legend(facecolor=CARD_BG, labelcolor=TEXT, fontsize=7)

# ── HASHTAGS vs ENGAGEMENT ────────────────────
ax_hash.scatter(df['hashtags'], df['engagement_rate'], c=ORANGE,
                alpha=0.35, s=16, edgecolors='none')
h_m, h_b = np.polyfit(df['hashtags'], df['engagement_rate'], 1)
hx = np.linspace(0, 30, 100)
ax_hash.plot(hx, h_m*hx+h_b, color=PINK, linewidth=1.5)
style_ax(ax_hash, 'Hashtags vs Engagement Rate')
ax_hash.set_xlabel('Number of Hashtags')
ax_hash.set_ylabel('Engagement Rate (%)')

# ── PIE: LABEL DISTRIBUTION ───────────────────
counts = df['engagement_label'].value_counts()
ax_pie.pie(counts, labels=counts.index,
           colors=[eng_colors[l] for l in counts.index],
           autopct='%1.1f%%', startangle=140,
           textprops={'color': TEXT, 'fontsize': 8},
           wedgeprops={'linewidth': 0.5, 'edgecolor': BG})
ax_pie.set_facecolor(CARD_BG)
ax_pie.set_title('Engagement Level Distribution', color=TEXT,
                 fontsize=10, fontweight='bold', pad=8)

# ── HEATMAP: CORRELATION ──────────────────────
numeric_cols = ['followers','likes','comments','shares','saves',
                'reach','impressions','hashtags','engagement_rate']
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax_heatmap, mask=mask, cmap='RdPu',
            annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.4, linecolor='#222244',
            cbar_kws={'shrink': 0.7})
ax_heatmap.set_facecolor(CARD_BG)
ax_heatmap.set_title('Feature Correlation Heatmap', color=TEXT,
                     fontsize=10, fontweight='bold', pad=8)
ax_heatmap.tick_params(colors=LIGHT, labelsize=7)

plt.savefig('/home/claude/ig_dashboard.png', dpi=160, bbox_inches='tight',
            facecolor=BG)
plt.close()
print("\nDashboard saved → ig_dashboard.png")
