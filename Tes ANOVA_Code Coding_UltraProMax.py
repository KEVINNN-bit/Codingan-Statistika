
import os
import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import seaborn as sns

# Buat folder khusus grafik untuk artikel
os.makedirs("grafik_artikel", exist_ok=True)

# 1. Muat dataset hasil eksperimen
df = pd.read_csv(r"C:\Users\USER\OneDrive\文档\Project UAS Probstat\dataset_eksperimen_qr.csv")
df.to_csv(r"C:\Users\USER\OneDrive\文档\Project UAS Probstat\dataset_qr_spss.csv", index=False)
# Tetapkan urutan kategori agar rapi pada tabel dan grafik
urutan_ec = ["Low (7%)", "Medium (15%)", "High (30%)"]
urutan_uk = ["Kecil (150x150)", "Besar (300x300)"]
df["Error_Correction"] = pd.Categorical(df["Error_Correction"], categories=urutan_ec, ordered=True)
df["Ukuran_Gambar"] = pd.Categorical(df["Ukuran_Gambar"], categories=urutan_uk, ordered=True)

# ==========================================
# 4.1 STATISTIK DESKRIPTIF
# ==========================================
print("=== 1. STATISTIK DESKRIPTIF PER KOMBINASI (ms) ===")
desc_komb = df.groupby(["Error_Correction", "Ukuran_Gambar"], observed=False)["Waktu_Pembacaan_ms"].agg(
    n="count", mean="mean", std="std", median="median", min="min", max="max"
)
print(desc_komb.round(4))

print("\n=== 2. STATISTIK DESKRIPTIF PER FAKTOR UTAMA (ms) ===")
print(df.groupby("Error_Correction", observed=False)["Waktu_Pembacaan_ms"].agg(["count", "mean", "std", "median"]).round(4))
print(df.groupby("Ukuran_Gambar", observed=False)["Waktu_Pembacaan_ms"].agg(["count", "mean", "std", "median"]).round(4))

# ==========================================
# 4.2 UJI PRASYARAT (SEBELUM & SESUDAH TRANSFORMASI LOG)
# ==========================================
print("\n=== 3. UJI PRASYARAT PADA DATA ASLI (ms) ===")
model_raw = ols("Waktu_Pembacaan_ms ~ C(Error_Correction) * C(Ukuran_Gambar)", data=df).fit()
sw_raw_w, sw_raw_p = stats.shapiro(model_raw.resid)
grps_raw = [g["Waktu_Pembacaan_ms"].values for _, g in df.groupby(["Error_Correction", "Ukuran_Gambar"], observed=False)]
lev_raw_f, lev_raw_p = stats.levene(*grps_raw)
print(f"Shapiro-Wilk Residual (Asli) : W = {sw_raw_w:.4f}, p = {sw_raw_p:.4f}")
print(f"Levene Homogenitas (Asli)    : F = {lev_raw_f:.4f}, p = {lev_raw_p:.4f}")

# Transformasi logaritma natural ln(Y)
df["Log_Waktu"] = np.log(df["Waktu_Pembacaan_ms"])
model_log = ols("Log_Waktu ~ C(Error_Correction) * C(Ukuran_Gambar)", data=df).fit()
sw_log_w, sw_log_p = stats.shapiro(model_log.resid)
grps_log = [g["Log_Waktu"].values for _, g in df.groupby(["Error_Correction", "Ukuran_Gambar"], observed=False)]
lev_log_f, lev_log_p = stats.levene(*grps_log)

print("\n=== 4. UJI PRASYARAT SETELAH TRANSFORMASI ln(Y) ===")
print(f"Shapiro-Wilk Residual (Log)  : W = {sw_log_w:.4f}, p = {sw_log_p:.4f}")
print(f"Levene Homogenitas (Log)     : F = {lev_log_f:.4f}, p = {lev_log_p:.4f}")

# ==========================================
# 4.3 ANOVA FAKTORIAL & UKURAN EFEK (ETA SQUARED)
# ==========================================
anova_log = sm.stats.anova_lm(model_log, typ=2)
anova_log["mean_sq"] = anova_log["sum_sq"] / anova_log["df"]
ss_total = anova_log["sum_sq"].sum()
ss_resid = anova_log.loc["Residual", "sum_sq"]
anova_log["eta_sq"] = anova_log["sum_sq"] / ss_total
anova_log["partial_eta_sq"] = anova_log["sum_sq"] / (anova_log["sum_sq"] + ss_resid)
anova_log.loc["Residual", ["eta_sq", "partial_eta_sq"]] = np.nan

print("\n=== 5. TABEL ANOVA FAKTORIAL (DATA TRANSFORMASI ln(Y)) ===")
print(anova_log[["sum_sq", "df", "mean_sq", "F", "PR(>F)", "eta_sq", "partial_eta_sq"]].round(4))

# ==========================================
# UJI LANJUT TUKEY HSD
# ==========================================
print("\n=== 6. UJI LANJUT TUKEY HSD (FAKTOR UKURAN GAMBAR) ===")
print(pairwise_tukeyhsd(df["Log_Waktu"], df["Ukuran_Gambar"], alpha=0.05))

print("\n=== 7. UJI LANJUT TUKEY HSD (ANTAR 6 KOMBINASI PERLAKUAN) ===")
df["Kombinasi"] = df["Error_Correction"].astype(str) + " | " + df["Ukuran_Gambar"].astype(str)
print(pairwise_tukeyhsd(df["Log_Waktu"], df["Kombinasi"], alpha=0.05))

from matplotlib.ticker import FuncFormatter

def koma(x, pos):
    """Ubah angka 0.2 -> 0,2 (juga 12.5 -> 12,5 dan minus tetap rapi)."""
    return f"{x:g}".replace(".", ",").replace("-", "\u2212")

def format_koma(ax, x=False, y=True):
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(koma))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(koma))
# ==========================================
# VISUALISASI (300 DPI, TANPA FRAME TEPI)
# ==========================================
sns.set_theme(style="whitegrid", font_scale=0.95)

# Grafik 1: Boxplot Distribusi Waktu Pembacaan (Bab 4.1)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sns.boxplot(
    data=df, x="Error_Correction", y="Waktu_Pembacaan_ms",
    hue="Ukuran_Gambar", palette=["#2E86AB", "#F18F01"], ax=ax, width=0.6
)
ax.set_xlabel("Tingkat Error Correction")
ax.set_ylabel("Waktu Pembacaan QR Code (ms)")
ax.legend(title="Ukuran Gambar", frameon=False)
sns.despine()
format_koma(ax, y=True)
plt.tight_layout()
plt.savefig("grafik_artikel/gambar_boxplot_waktu_qr.png", dpi=300, bbox_inches="tight")
plt.close()

# Grafik 2: Q-Q Plot Residual Sebelum & Sesudah Transformasi Log (Bab 4.2)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
stats.probplot(model_raw.resid, dist="norm", plot=axes[0])
axes[0].set_title("(a) Residual Data Asli")
axes[0].set_xlabel("Kuantil Teoretis")
axes[0].set_ylabel("Nilai Residual")

stats.probplot(model_log.resid, dist="norm", plot=axes[1])
axes[1].set_title("(b) Residual Setelah Transformasi ln(Y)")
axes[1].set_xlabel("Kuantil Teoretis")
axes[1].set_ylabel("Nilai Residual")

for a in axes:
    format_koma(a, x=True, y=True)
    sns.despine(ax=a)
plt.tight_layout()
plt.savefig("grafik_artikel/gambar_qqplot_residual.png", dpi=300, bbox_inches="tight")
plt.close()

# Grafik 3: Interaction Plot (Bab 4.3)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sns.pointplot(
    data=df, x="Error_Correction", y="Waktu_Pembacaan_ms",
    hue="Ukuran_Gambar", palette=["#2E86AB", "#F18F01"],
    markers=["o", "s"], linestyles=["-", "--"],
    errorbar="se", capsize=0.08, ax=ax
)
ax.set_xlabel("Tingkat Error Correction")
ax.set_ylabel("Rata-rata Waktu Pembacaan (ms) ± SE")
ax.legend(title="Ukuran Gambar", frameon=False)
format_koma(ax, y=True)
sns.despine()
plt.tight_layout()
plt.savefig("grafik_artikel/gambar_interaction_plot.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSemua grafik 300 dpi berhasil disimpan di folder 'grafik_artikel/'.")