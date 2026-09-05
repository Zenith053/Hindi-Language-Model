"""
One-off script generating the figures embedded in report/Report.md, from
the actual pipeline outputs (dataset/final/*/stats.json, tokenizer eval
jsons, tokenizer freq-report jsons) -- no fabricated numbers. Not part of
the data_preprocessing/ pipeline; run once to (re)produce report/figures/.

Style follows the project's dataviz convention: sequential single-hue bars
for magnitude comparisons, categorical blue/orange for the two-series
comparisons, Hindi assigned blue and Nepali orange consistently across
every chart in the report.

Run with the project venv (works from any cwd):
    myenv/bin/python report/make_figures.py
"""

import json
import os

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

matplotlib.use("Agg")

DEVANAGARI_FONT_PATH = "/usr/share/fonts/google-noto-vf/NotoSansDevanagari[wght].ttf"
fm.fontManager.addfont(DEVANAGARI_FONT_PATH)
DEVANAGARI_FONT = fm.FontProperties(fname=DEVANAGARI_FONT_PATH)
# Kept off the global rcParams on purpose: Noto Sans Devanagari has no Latin
# glyphs, so setting it globally blanks out every English title/axis label.
# Applied per-tick-label instead, only where the label actually has Devanagari.

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(SCRIPT_DIR, "..")
OUT_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# --- palette (light mode, project dataviz reference) ---
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"      # Hindi, series-1
ORANGE = "#eb6834"    # Nepali, series-2
GRAY = "#c3c2b7"       # de-emphasis (downloaded / context)

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def style_axes(ax, x_grid=True, y_grid=False):
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    if x_grid:
        ax.xaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    if y_grid:
        ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def fmt_m(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


# ---------------------------------------------------------------------------
# 1-2. Per-source word counts (final, near-deduped) -- horizontal bar, one hue
# ---------------------------------------------------------------------------

def source_bar(fig_name, title, sources_words, color, out_words_total):
    items = sorted(sources_words.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.2), dpi=150)
    bars = ax.barh(names, vals, color=color, height=0.62, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + out_words_total * 0.01, b.get_y() + b.get_height() / 2,
                fmt_m(v), va="center", ha="left", fontsize=9, color=INK_SECONDARY)

    ax.set_xlim(0, out_words_total * 1.16)
    ax.xaxis.set_major_formatter(lambda v, _: fmt_m(v) if v > 0 else "0")
    ax.set_xlabel("Words (near-deduped, dataset/final/)")
    ax.set_title(title, fontsize=13, color=INK_PRIMARY, loc="left", pad=12)
    style_axes(ax)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fig_name))
    plt.close(fig)


hindi_sources = {
    "wikipedia": 47_083_035, "wikisource": 22_082_770, "pib_hindi": 3_422_544,
    "jagran": 233_771, "bhaskar": 181_722, "gigalekh": 241_528_060,
    "indiccorp": 122_431_249, "iitb": 59_824_639,
}
nepali_sources = {
    "wikipedia": 6_361_266, "wikibooks": 430_013, "onlinekhabar": 3_695_403,
    "nepalnews": 2_771_593, "nepalpatra": 2_196_843, "deshsanchar": 399_041,
    "sangraha": 176_811_251, "indiccorp": 137_238_552, "nepali_text_corpus": 136_693_790,
    "iitb": 9_063_092, "gorkhapatraonline": 8_252_108, "kantipur_epaper": 11_223_142,
}

source_bar("hindi_sources.png", "Hindi — final corpus composition by source",
           hindi_sources, BLUE, max(hindi_sources.values()))
source_bar("nepali_sources.png", "Nepali — final corpus composition by source",
           nepali_sources, ORANGE, max(nepali_sources.values()))

# ---------------------------------------------------------------------------
# 3. Manual vs. downloaded token split -- stacked horizontal bar, emphasis form
# ---------------------------------------------------------------------------

manual = {"Hindi": 114_236_450, "Nepali": 54_885_229}
downloaded = {"Hindi": 570_324_691, "Nepali": 671_353_790}
target_line = 0.20

fig, ax = plt.subplots(figsize=(8, 3.3), dpi=150)
langs = ["Hindi", "Nepali"]
totals = {l: manual[l] + downloaded[l] for l in langs}
manual_pct = {l: manual[l] / totals[l] for l in langs}
y = range(len(langs))

ax.barh(y, [manual_pct[l] for l in langs], color=BLUE, height=0.5, zorder=3, label="Manual / scraped")
ax.barh(y, [1 - manual_pct[l] for l in langs], left=[manual_pct[l] for l in langs],
        color=GRAY, height=0.5, zorder=3, label="Downloaded / bulk")
ax.axvline(target_line, color=INK_PRIMARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
ax.text(target_line + 0.015, 1.32, "20% requirement", fontsize=9,
        color=INK_PRIMARY, ha="left", va="center")

for i, l in enumerate(langs):
    ax.text(manual_pct[l] / 2, i, f"{manual_pct[l]:.1%}", va="center", ha="center",
             fontsize=10, color="white", fontweight="bold")

ax.set_yticks(list(y))
ax.set_yticklabels(langs)
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
ax.set_title("Manual-collection share vs. the 20% requirement", fontsize=13,
              color=INK_PRIMARY, loc="left", pad=14)
style_axes(ax)
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False,
          fontsize=9, labelcolor=INK_SECONDARY)
fig.subplots_adjust(bottom=0.22, top=0.82)
fig.savefig(os.path.join(OUT_DIR, "manual_vs_downloaded.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# 4-5. BPE vs Unigram fertility by vocab size -- grouped bar, categorical
# ---------------------------------------------------------------------------

def fertility_bar(fig_name, title, vocab_sizes, bpe_vals, uni_vals):
    x = range(len(vocab_sizes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    b1 = ax.bar([i - width / 2 for i in x], bpe_vals, width, color=BLUE, zorder=3, label="BPE")
    b2 = ax.bar([i + width / 2 for i in x], uni_vals, width, color=ORANGE, zorder=3, label="Unigram")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}",
                     ha="center", va="bottom", fontsize=8.5, color=INK_SECONDARY)
    ax.set_xticks(list(x))
    ax.set_xticklabels(vocab_sizes)
    ax.set_xlabel("Vocabulary size")
    ax.set_ylabel("Fertility (tokens / word, lower = better)")
    ax.set_ylim(0, max(bpe_vals + uni_vals) * 1.18)
    ax.set_title(title, fontsize=13, color=INK_PRIMARY, loc="left", pad=12)
    style_axes(ax, x_grid=False, y_grid=True)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fig_name))
    plt.close(fig)


fertility_bar("hindi_fertility.png", "Hindi tokenizer — BPE vs. Unigram fertility (held-out)",
              ["10K", "15K", "20K"], [1.479, 1.418, 1.376], [1.451, 1.400, 1.364])
fertility_bar("nepali_fertility.png", "Nepali tokenizer — BPE vs. Unigram fertility (overall)",
              ["10K", "15K", "20K"], [1.612, 1.514, 1.456], [1.587, 1.495, 1.444])

# ---------------------------------------------------------------------------
# 6-7. Top-15 token frequency (final Unigram 10K models) -- horizontal bar
# ---------------------------------------------------------------------------

def freq_bar(fig_name, title, freq_report_path, color):
    with open(freq_report_path, encoding="utf-8") as f:
        d = json.load(f)
    pieces = d["token_frequency"]["top_pieces"][:15]
    pieces = list(reversed(pieces))  # largest at top
    # "_" reads clearer than SentencePiece's U+2581 word-start marker in a chart
    labels = [p["piece"].replace("▁", "_") for p in pieces]
    shares = [p["share"] * 100 for p in pieces]

    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
    bars = ax.barh(range(len(labels)), shares, color=color, height=0.62, zorder=3)
    for b, v in zip(bars, shares):
        ax.text(b.get_width() + max(shares) * 0.015, b.get_y() + b.get_height() / 2,
                 f"{v:.2f}%", va="center", ha="left", fontsize=8.5, color=INK_SECONDARY)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=12)
    for text_obj, label in zip(ax.get_yticklabels(), labels):
        if any("ऀ" <= ch <= "ॿ" for ch in label):
            text_obj.set_fontproperties(DEVANAGARI_FONT)
            text_obj.set_fontsize(13)
    ax.set_xlim(0, max(shares) * 1.2)
    ax.set_xlabel("Share of all sampled tokens")
    ax.set_title(title, fontsize=13, color=INK_PRIMARY, loc="left", pad=12)
    style_axes(ax)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fig_name))
    plt.close(fig)


freq_bar("hindi_token_freq.png", "Hindi — most frequent tokenizer pieces (10K Unigram)",
         os.path.join(ROOT, "hindi", "tokenizer", "hindi_unigram_10000_freq_report.json"), BLUE)
freq_bar("nepali_token_freq.png", "Nepali — most frequent tokenizer pieces (10K Unigram)",
         os.path.join(ROOT, "nepali", "tokenizer", "nepali_unigram_10000_freq_report.json"), ORANGE)

# ---------------------------------------------------------------------------
# 8-9. Near-dedup: % of docs dropped per source (raw pipeline stats) -- bar
# ---------------------------------------------------------------------------

def dedup_loss_bar(fig_name, title, rates, color):
    items = sorted(rates.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(names) + 1.2), dpi=150)
    bars = ax.barh(names, vals, color=color, height=0.62, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + max(vals) * 0.02, b.get_y() + b.get_height() / 2,
                 f"{v:.2f}%", va="center", ha="left", fontsize=9, color=INK_SECONDARY)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("Docs dropped by near-dedup, as % of docs_in")
    ax.set_title(title, fontsize=13, color=INK_PRIMARY, loc="left", pad=12)
    style_axes(ax)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fig_name))
    plt.close(fig)


hindi_dedup_rates = {
    "wikipedia": 2718 / 140517 * 100, "wikisource": 109 / 74969 * 100,
    "pib_hindi": 23 / 3894 * 100, "jagran": 2 / 500 * 100, "bhaskar": 0 / 500 * 100,
    "gigalekh": 134 / 294611 * 100, "indiccorp": 2224 / 2129420 * 100,
    "iitb": 3287 / 166243 * 100,
}
nepali_dedup_rates = {
    "wikipedia": 604 / 27299 * 100, "wikibooks": 5 / 182 * 100,
    "onlinekhabar": 67 / 9979 * 100, "nepalnews": 229 / 9946 * 100,
    "nepalpatra": 1122 / 9976 * 100, "deshsanchar": 268 / 1964 * 100,
    "sangraha": 6557 / 4768753 * 100, "indiccorp": 41367 / 4116995 * 100,
    "nepali_text_corpus": 29316 / 581933 * 100, "iitb": 2948 / 37570 * 100,
    "gorkhapatraonline": 0.0, "kantipur_epaper": 0.0,
}

dedup_loss_bar("hindi_dedup_loss.png", "Hindi — % of docs dropped by near-dedup, by source",
               hindi_dedup_rates, BLUE)
dedup_loss_bar("nepali_dedup_loss.png", "Nepali — % of docs dropped by near-dedup, by source",
               nepali_dedup_rates, ORANGE)

print(f"Wrote 9 figures to {OUT_DIR}")
