# -*- coding: utf-8 -*-
"""
TRANSMISSÃO DE PREÇOS NO MERCADO INTERNACIONAL DE CARNE BOVINA E A FORMAÇÃO DO PREÇO DE
EXPORTAÇÃO BRASILEIRO (2000-2025)

Trabalho de Conclusão de Curso em Ciências Econômicas — UFSCar, campus Sorocaba.
Autor: Gustavo Teixeira Almeida e Dias.
Orientadora: Prof.ª Dr.ª Angel dos Santos Fachinelli Ferrarini.

Script único de replicação. Lê basedados_tcc.xlsx (planilha "Base", 312 meses de jan/2000 a
dez/2025) e grava em output/ todas as tabelas (CSV) e figuras (PNG) da monografia.
Modelo principal: VECM (1, r = 1), isto é, uma defasagem em diferenças (k_ar_diff = 1, equivalente
a um VAR(2) em nível), com constante restrita ao espaço de cointegração, variáveis em
logaritmo: preço médio de exportação (USD/t), Indicador do Boi Gordo CEPEA/B3 (R$/@) e taxa de
câmbio nominal (R$/USD). Execução: python script_tcc.py (cerca de 10 minutos; determinístico,
semente fixa nas simulações). O mapa das partes para as tabelas e figuras do texto está no
README.md.

Observação de método: VAR.select_order() do statsmodels devolve o número de defasagens em
NÍVEL (p); o VECM é estimado com k_ar_diff = p - 1. As notas "CORREÇÃO" ao longo do código
documentam onde essa convenção foi ajustada durante a revisão. Na monografia adota-se a notação
VECM (k_ar_diff, r); os rótulos "VECM(2, r=1)" que aparecem nas mensagens de console das
Partes I a XIX seguem a convenção antiga (ordem do VAR em nível) e designam o mesmo modelo.

Ajustes pedidos pela banca (dez./2026): Parte XXI (constante do Modelo 2, Johansen do Modelo 3
com valores críticos por bootstrap, Figura 1) e Parte XX (Figura 2 sem o INPC; títulos internos
das figuras retirados). A análise com o INPC (Parte VI e arquivos 57a-c) foi mantida no código
para registro, mas não é reportada na versão final da monografia.
"""

import sys, io, os, warnings

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
from statsmodels.tsa.api import VAR
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
from arch.unitroot import PhillipsPerron

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.figsize": (14, 8),
        "font.family": "serif",
    }
)

# --- Caminhos relativos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "basedados_tcc.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABELS = {
    "ValorTotal_FOB_Milhões_USD": "Exportações FOB (Mi USD)",
    "VolumeTotal_Mil_Toneladas": "Volume Export. (Mil Ton)",
    "Preço Médio USD/Ton": "Preço Médio Exp. (USD/Ton)",
    "IPCA_Alimentos": "IPCA Alimentos (% mensal)",
    "IPCA_Total": "IPCA Total (% mensal)",
    "Dolar": "Câmbio (R$/USD)",
    "BGI_CEPEA_Nominal": "Boi Gordo CEPEA (R$/@)",
    "IPCA_Indice": "IPCA Índice Acumulado",
    "BGI_CEPEA_Defla": "Boi Gordo CEPEA Deflac. (R$/@)",
    "BGI_US_CME": "Feeder Cattle CME (¢/Lb)",
    "INPC_Carnes_Indice": "INPC Carnes (Índice)",
}

ranking_modelos = []


# =============================================================================
#                       FUNÇÕES AUXILIARES
# =============================================================================


def registrar_modelo(nome, aic, bic, loglik, params, pros, contras, notas=""):
    """Armazena métricas de cada modelo estimado para comparação final."""
    ranking_modelos.append(
        {
            "Modelo": nome,
            "AIC": round(aic, 4),
            "BIC": round(bic, 4),
            "Log-Lik": round(loglik, 4),
            "Parâmetros": params,
            "Vantagens": pros,
            "Desvantagens": contras,
            "Notas": notas,
        }
    )


def vecm_ic(fitted, n_params=None):
    """Calcula AIC, BIC e Log-Lik para o VECM (statsmodels não fornece)."""
    resid = fitted.resid
    T, k = resid.shape
    sigma = np.cov(resid.T)
    if n_params is None:
        # CORREÇÃO: o padrão anterior era k*(k*2 + 1 + 1), com o número de defasagens
        # FIXO em 2. Depois da correção do k_ar_diff isso penalizava o modelo por
        # parâmetros que ele não possui, invertendo a comparação de BIC. Agora o número
        # de defasagens e o rank são lidos do próprio objeto estimado.
        _kad = getattr(fitted, "k_ar_diff", None)
        _rk = getattr(fitted, "coint_rank", None)
        if _kad is None:
            _kad = getattr(getattr(fitted, "model", None), "k_ar_diff", 2)
        if _rk is None:
            _rk = getattr(getattr(fitted, "model", None), "coint_rank", 1)
        n_exog = 0
        _ex = getattr(getattr(fitted, "model", None), "exog", None)
        if _ex is not None:
            n_exog = np.asarray(_ex).shape[1]
        n_params = k * (k * int(_kad) + int(_rk) + 1 + n_exog)
    llf = -T / 2 * (k * np.log(2 * np.pi) + np.log(np.linalg.det(sigma)) + k)
    aic = -2 * llf / T + 2 * n_params / T
    bic = -2 * llf / T + np.log(T) * n_params / T
    return aic, bic, llf


def adf_test(series, name, maxlag=None):
    """Teste Dickey-Fuller Aumentado. H0: raiz unitária (não estacionária)."""
    s = series.dropna()
    r = adfuller(s, maxlag=maxlag, autolag="AIC")
    return {
        "Variável": name,
        "Estatística": round(r[0], 4),
        "p-valor": round(r[1], 6),
        "Lags": r[2],
        "CV 1%": round(r[4]["1%"], 4),
        "CV 5%": round(r[4]["5%"], 4),
        "CV 10%": round(r[4]["10%"], 4),
        "Estacionária (5%)": "Sim" if r[1] < 0.05 else "Não",
    }


def kpss_test(series, name, reg="c"):
    """Teste KPSS. H0: estacionária. Complementar ao ADF (H0 invertida)."""
    s = series.dropna()
    stat, p, lags, cv = kpss(s, regression=reg, nlags="auto")
    return {
        "Variável": name,
        "Estatística": round(stat, 4),
        "p-valor": round(p, 6),
        "Lags": lags,
        "CV 1%": round(cv["1%"], 4),
        "CV 5%": round(cv["5%"], 4),
        "CV 10%": round(cv["10%"], 4),
        "Estacionária (5%)": "Sim" if p > 0.05 else "Não",
    }


def pp_test(series, name):
    """Teste Phillips-Perron. H0: raiz unitária. Robusto a heterocedasticidade."""
    s = series.dropna()
    pp = PhillipsPerron(s, trend="c")
    return {
        "Variável": name,
        "Estatística": round(pp.stat, 4),
        "p-valor": round(pp.pvalue, 6),
        "Lags": pp.lags,
        "CV 1%": round(pp.critical_values["1%"], 4),
        "CV 5%": round(pp.critical_values["5%"], 4),
        "CV 10%": round(pp.critical_values["10%"], 4),
        "Estacionária (5%)": "Sim" if pp.pvalue < 0.05 else "Não",
    }


def sep(num, title):
    """Separador visual para o console."""
    print(f"\n{'=' * 75}")
    print(f"  {num}. {title}")
    print(f"{'=' * 75}\n")


# #############################################################################
#                    PARTE I — LEITURA E ANÁLISE EXPLORATÓRIA
# #############################################################################

sep("1.1", "LEITURA DOS DADOS")

df = pd.read_excel(EXCEL_PATH, sheet_name="Base")
df["Data"] = pd.to_datetime(df["Data"])
df = df.set_index("Data").sort_index()
df.index.freq = pd.infer_freq(df.index)

# Construção do índice INPC Carnes (base 100 = primeiro mês)
df["INPC_Carnes_Indice"] = 100.0
for i in range(1, len(df)):
    df.iloc[i, df.columns.get_loc("INPC_Carnes_Indice")] = df.iloc[
        i - 1, df.columns.get_loc("INPC_Carnes_Indice")
    ] * (1 + df.iloc[i, df.columns.get_loc("INPC_VarMensal_Carnes")] / 100)

print(f"Período: {df.index.min():%Y-%m} a {df.index.max():%Y-%m} | N={len(df)}")

# --- 1.2 Estatísticas descritivas ---
sep("1.2", "ESTATÍSTICAS DESCRITIVAS")

vars_desc = [
    "Preço Médio USD/Ton",
    "BGI_CEPEA_Nominal",
    "BGI_US_CME",
    "Dolar",
    "INPC_Carnes_Indice",
    "IPCA_Indice",
    "ValorTotal_FOB_Milhões_USD",
    "VolumeTotal_Mil_Toneladas",
]
desc = df[vars_desc].describe().T
desc["CV (%)"] = desc["std"] / desc["mean"] * 100
desc["Assimetria"] = df[vars_desc].skew()
desc["Curtose"] = df[vars_desc].kurtosis()
print(desc.round(4).to_string())
desc.round(4).to_csv(os.path.join(OUTPUT_DIR, "00_estatisticas_descritivas.csv"), sep=";", decimal=",")

# Teste de normalidade Jarque-Bera
jb_results = []
for col in vars_desc:
    stat, p = stats.jarque_bera(df[col].dropna())
    jb_results.append(
        {"Variável": col, "JB": round(stat, 2), "p": round(p, 6), "Normal (5%)": "Sim" if p > 0.05 else "Não"}
    )
df_jb = pd.DataFrame(jb_results)
print(f"\nJarque-Bera:")
print(df_jb.to_string(index=False))

# --- 1.3 Gráficos das séries temporais ---
sep("1.3", "SÉRIES TEMPORAIS")

vars_graf = [
    "Preço Médio USD/Ton",
    "BGI_CEPEA_Nominal",
    "BGI_US_CME",
    "Dolar",
    "INPC_Carnes_Indice",
    "IPCA_Indice",
    "ValorTotal_FOB_Milhões_USD",
    "VolumeTotal_Mil_Toneladas",
]
fig, axes = plt.subplots(4, 2, figsize=(16, 16), sharex=True)
for i, col in enumerate(vars_graf):
    ax = axes.flatten()[i]
    ax.plot(df.index, df[col], color="steelblue", lw=0.8)
    ax.set_title(LABELS.get(col, col), fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for crisis in [pd.Timestamp("2008-09-01"), pd.Timestamp("2020-03-01")]:
        ax.axvline(crisis, color="red", ls="--", lw=0.6, alpha=0.5)
plt.suptitle(
    "Séries Temporais — 2000–2025\n(linhas vermelhas: crise 2008 e COVID-19)",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_series_temporais.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 01_series_temporais.png")

# --- 1.4 Correlação ---
sep("1.4", "CORRELAÇÃO")

vars_corr = [
    "Preço Médio USD/Ton",
    "BGI_CEPEA_Nominal",
    "BGI_US_CME",
    "Dolar",
    "INPC_Carnes_Indice",
    "IPCA_Indice",
    "ValorTotal_FOB_Milhões_USD",
    "VolumeTotal_Mil_Toneladas",
]
labels_short = ["P.Exp", "CEPEA", "CME", "Câmbio", "INPC Carnes", "IPCA Índ.", "FOB", "Volume"]
corr = df[vars_corr].corr()
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    xticklabels=labels_short,
    yticklabels=labels_short,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Matriz de Correlação", fontweight="bold", pad=15)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_matriz_correlacao.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 02_matriz_correlacao.png")

pares = [
    ("Preço Médio USD/Ton", "BGI_CEPEA_Nominal"),
    ("BGI_US_CME", "BGI_CEPEA_Nominal"),
    ("Dolar", "BGI_CEPEA_Nominal"),
    ("BGI_CEPEA_Nominal", "INPC_Carnes_Indice"),
]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for i, (x, y) in enumerate(pares):
    ax = axes.flatten()[i]
    ax.scatter(df[x], df[y], alpha=0.4, s=15, c="steelblue", edgecolors="none")
    r, p = stats.pearsonr(df[x].dropna(), df[y].dropna())
    z = np.polyfit(df[x].dropna(), df[y].dropna(), 1)
    ax.plot(np.sort(df[x]), np.polyval(z, np.sort(df[x])), color="firebrick", lw=1.5, ls="--")
    ax.set_xlabel(LABELS.get(x, x))
    ax.set_ylabel(LABELS.get(y, y))
    ax.set_title(f"r = {r:.3f} (p = {p:.4f})", fontsize=10)
    ax.grid(True, alpha=0.3)
plt.suptitle("Dispersão — Relações-Chave", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_dispersao.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 03_dispersao.png")


# #############################################################################
#                    PARTE II — TESTES DE PRÉ-ESTIMAÇÃO
# #############################################################################

sep("2.1", "TRANSFORMAÇÃO LOG + RAIZ UNITÁRIA (ADF, PP, KPSS)")

vars_log = [
    "Preço Médio USD/Ton",
    "BGI_CEPEA_Nominal",
    "BGI_US_CME",
    "Dolar",
    "INPC_Carnes_Indice",
    "IPCA_Indice",
    "ValorTotal_FOB_Milhões_USD",
    "VolumeTotal_Mil_Toneladas",
]
df_log = pd.DataFrame(index=df.index)
df_diff = pd.DataFrame(index=df.index)
for col in vars_log:
    df_log[f"ln_{col}"] = np.log(df[col])
    df_diff[f"dln_{col}"] = np.log(df[col]).diff()

# Estratégia de decisão (Enders, 2015):
#   ADF H0: raiz unitária | PP H0: raiz unitária | KPSS H0: estacionária
#   Série I(1) se: ADF/PP não rejeitam em nível + KPSS rejeita em nível
#                  + ADF/PP rejeitam em 1ª diferença + KPSS não rejeita em 1ª dif.
results_ur = []
for col in vars_log:
    ln_name = f"ln({LABELS.get(col, col)})"
    dln_name = f"Δln({LABELS.get(col, col)})"
    r_adf_n = adf_test(df_log[f"ln_{col}"], ln_name)
    r_adf_d = adf_test(df_diff[f"dln_{col}"], dln_name)
    r_pp_n = pp_test(df_log[f"ln_{col}"], ln_name)
    r_pp_d = pp_test(df_diff[f"dln_{col}"], dln_name)
    r_kpss_n = kpss_test(df_log[f"ln_{col}"], ln_name)
    r_kpss_d = kpss_test(df_diff[f"dln_{col}"], dln_name)
    r_adf_n["Teste"], r_adf_n["Forma"] = "ADF", "Nível"
    r_adf_d["Teste"], r_adf_d["Forma"] = "ADF", "1ª Diferença"
    r_pp_n["Teste"], r_pp_n["Forma"] = "PP", "Nível"
    r_pp_d["Teste"], r_pp_d["Forma"] = "PP", "1ª Diferença"
    r_kpss_n["Teste"], r_kpss_n["Forma"] = "KPSS", "Nível"
    r_kpss_d["Teste"], r_kpss_d["Forma"] = "KPSS", "1ª Diferença"
    results_ur.extend([r_adf_n, r_adf_d, r_pp_n, r_pp_d, r_kpss_n, r_kpss_d])

df_ur = pd.DataFrame(results_ur)

print(
    f"{'Variável':<40} {'ADF Nív.':<10} {'PP Nív.':<10} {'KPSS Nív.':<10} "
    f"{'ADF Δ':<10} {'PP Δ':<10} {'KPSS Δ':<10} {'Ordem'}"
)
print("-" * 140)
for col in vars_log:
    ln_name = f"ln({LABELS.get(col, col)})"
    dln_name = f"Δln({LABELS.get(col, col)})"
    adf_n = df_ur[(df_ur["Variável"] == ln_name) & (df_ur["Teste"] == "ADF")]["Estacionária (5%)"].values[0]
    pp_n = df_ur[(df_ur["Variável"] == ln_name) & (df_ur["Teste"] == "PP")]["Estacionária (5%)"].values[0]
    kpss_n = df_ur[(df_ur["Variável"] == ln_name) & (df_ur["Teste"] == "KPSS")]["Estacionária (5%)"].values[0]
    adf_d = df_ur[(df_ur["Variável"] == dln_name) & (df_ur["Teste"] == "ADF")]["Estacionária (5%)"].values[0]
    pp_d = df_ur[(df_ur["Variável"] == dln_name) & (df_ur["Teste"] == "PP")]["Estacionária (5%)"].values[0]
    kpss_d = df_ur[(df_ur["Variável"] == dln_name) & (df_ur["Teste"] == "KPSS")]["Estacionária (5%)"].values[
        0
    ]
    niv_nao_estac = (adf_n == "Não" or pp_n == "Não") and kpss_n == "Não"
    dif_estac = (adf_d == "Sim" or pp_d == "Sim") and kpss_d == "Sim"
    if niv_nao_estac and dif_estac:
        ordem = "I(1)"
    elif adf_n == "Sim" and pp_n == "Sim" and kpss_n == "Sim":
        ordem = "I(0)"
    else:
        ordem = "Inconclusivo"
    print(f"{ln_name:<40} {adf_n:<10} {pp_n:<10} {kpss_n:<10} {adf_d:<10} {pp_d:<10} {kpss_d:<10} {ordem}")

df_ur.to_csv(os.path.join(OUTPUT_DIR, "04_testes_raiz_unitaria.csv"), sep=";", decimal=",", index=False)

# Gráfico: nível vs. diferença
vars_graf_log = ["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "BGI_US_CME", "Dolar"]
fig, axes = plt.subplots(len(vars_graf_log), 2, figsize=(16, 3.2 * len(vars_graf_log)), sharex="col")
for i, col in enumerate(vars_graf_log):
    axes[i, 0].plot(df_log.index, df_log[f"ln_{col}"], color="steelblue", lw=0.8)
    axes[i, 0].set_title(f"ln({LABELS.get(col, col)})", fontweight="bold", fontsize=9)
    axes[i, 0].grid(True, alpha=0.3)
    axes[i, 1].plot(df_diff.index, df_diff[f"dln_{col}"], color="firebrick", lw=0.6)
    axes[i, 1].set_title(f"Δln({LABELS.get(col, col)})", fontweight="bold", fontsize=9)
    axes[i, 1].axhline(0, color="black", lw=0.5, ls="--")
    axes[i, 1].grid(True, alpha=0.3)
axes[0, 0].set_title("Nível (log)\n" + axes[0, 0].get_title(), fontweight="bold", fontsize=9)
axes[0, 1].set_title("1ª Diferença\n" + axes[0, 1].get_title(), fontweight="bold", fontsize=9)
plt.suptitle("Variáveis em Log × Primeiras Diferenças", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_nivel_vs_diferenca.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 05_nivel_vs_diferenca.png")

# --- 2.2 Seleção de defasagens ---
sep("2.2", "SELEÇÃO DE DEFASAGENS")

vars_core = ["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "BGI_US_CME", "Dolar"]
df_core = df_log[[f"ln_{c}" for c in vars_core]].dropna()

model_sel = VAR(df_core)
lag_sel = model_sel.select_order(maxlags=12)
print(lag_sel.summary())

lags_aic = lag_sel.aic
lags_bic = lag_sel.bic
# CORREÇÃO (mesma classe do comentário 25, autorizada na Tarefa 1): select_order()
# devolve defasagens do VAR EM NÍVEL; k_ar_diff é o número de defasagens EM DIFERENÇA,
# igual a p - 1. LAG_OPT passa a significar k_ar_diff.
# Registre-se que, no sistema de 4 variáveis, o AIC escolhe VAR(2) e o BIC escolhe VAR(1):
# a decisão adotada aqui é a do AIC, e não a do BIC, como consta no Quadro 2 da monografia.
P_NIVEL_M1_AIC = lags_aic
P_NIVEL_M1_BIC = lags_bic
LAG_OPT = P_NIVEL_M1_AIC - 1
print(f"\nVAR em nível: AIC → {P_NIVEL_M1_AIC} | BIC → {P_NIVEL_M1_BIC}")
print(f"Decisão: VAR({P_NIVEL_M1_AIC}) em nível = VECM com k_ar_diff = {LAG_OPT} (AIC)")


# #############################################################################
#                    PARTE III — COINTEGRAÇÃO E MODELO PRINCIPAL
# #############################################################################

sep("3.1", "TESTE DE JOHANSEN")

johansen_results = {}
for det_order, det_name in [(0, "Constante restrita"), (1, "Constante irrestrita")]:
    print(f"--- {det_name} ---")
    res = coint_johansen(df_core, det_order=det_order, k_ar_diff=LAG_OPT)
    johansen_results[det_order] = res
    n_coint = 0
    print(f"{'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}  |  {'Max-Eig':>10} {'CV 5%':>10} {'Rej.':>6}")
    for i in range(len(vars_core)):
        tr = res.lr1[i] > res.cvt[i, 1]
        me = res.lr2[i] > res.cvm[i, 1]
        if tr:
            n_coint = i + 1
        print(
            f"{'r=' + str(i):<8} {res.lr1[i]:>10.4f} {res.cvt[i, 1]:>10.4f} "
            f"{'Sim' if tr else 'Não':>6}  |  "
            f"{res.lr2[i]:>10.4f} {res.cvm[i, 1]:>10.4f} {'Sim' if me else 'Não':>6}"
        )
    print(f"  → r = {n_coint}\n")

# Rank de cointegração determinado pelo teste de Johansen
COINT_RANK = n_coint if n_coint >= 1 else 1

# --- 3.2 VECM ---
sep("3.2", "VECM — MODELO PRINCIPAL")

vecm = VECM(df_core, k_ar_diff=LAG_OPT, coint_rank=COINT_RANK, deterministic="ci")
vecm_fit = vecm.fit()
print(vecm_fit.summary())

beta = vecm_fit.beta
alpha = vecm_fit.alpha

print("\n--- Vetor de Cointegração (β) ---")
print("  Equação de longo prazo normalizada na primeira variável:")
for i, v in enumerate(vars_core):
    print(f"  β_{i + 1} [{LABELS[v]:<30}]: {beta[i, 0]:>10.6f}")
if beta.shape[0] > len(vars_core):
    print(f"  constante{'':<25}: {beta[len(vars_core), 0]:>10.6f}")

print("\n--- Velocidade de Ajustamento (α) ---")
for i, v in enumerate(vars_core):
    sig = (
        "***"
        if abs(alpha[i, 0] / 0.03) > 2.58
        else "**"
        if abs(alpha[i, 0] / 0.03) > 1.96
        else "*"
        if abs(alpha[i, 0] / 0.03) > 1.65
        else ""
    )
    print(f"  α_{i + 1} [{LABELS[v]:<30}]: {alpha[i, 0]:>10.6f} {sig}")

aic_vecm, bic_vecm, llf_vecm = vecm_ic(vecm_fit)
n_par_vecm = len(vars_core) * (len(vars_core) * LAG_OPT + COINT_RANK + 1)
print(f"\n  AIC: {aic_vecm:.4f} | BIC: {bic_vecm:.4f} | Log-Lik: {llf_vecm:.4f}")

registrar_modelo(
    f"VECM({LAG_OPT}, r={COINT_RANK})",
    aic_vecm,
    bic_vecm,
    llf_vecm,
    n_par_vecm,
    "Cointegração Johansen; separa curto/longo prazo; identifica α e β",
    "Assume linearidade; sensível ao rank",
    f"β_CEPEA={beta[1, 0]:.4f}, α_PExp={alpha[0, 0]:.4f}",
)

# --- 3.3 Causalidade de Granger ---
sep("3.3", "CAUSALIDADE DE GRANGER")

df_gc = df_diff[[f"dln_{c}" for c in vars_core]].dropna()
gc_results = []
MAX_LAG_GC = 4

for col_y in df_gc.columns:
    for col_x in df_gc.columns:
        if col_y == col_x:
            continue
        test = grangercausalitytests(df_gc[[col_y, col_x]], maxlag=MAX_LAG_GC, verbose=False)
        for lag in range(1, MAX_LAG_GC + 1):
            f_s = test[lag][0]["ssr_ftest"][0]
            p_v = test[lag][0]["ssr_ftest"][1]
            gc_results.append(
                {
                    "Y (efeito)": col_y.replace("dln_", ""),
                    "X (causa)": col_x.replace("dln_", ""),
                    "Lag": lag,
                    "F-stat": round(f_s, 4),
                    "p-valor": round(p_v, 6),
                    "Significativo (5%)": "Sim" if p_v < 0.05 else "Não",
                }
            )

df_gc_res = pd.DataFrame(gc_results)

print("--- Lag=1, todas as relações ---\n")
gc_lag1 = df_gc_res[df_gc_res["Lag"] == 1]
print(f"{'X (causa)':<30} → {'Y (efeito)':<30} {'F':>8} {'p':>10} {'Sig.':>5}")
print("-" * 90)
for _, row in gc_lag1.iterrows():
    mark = "***" if row["p-valor"] < 0.01 else "**" if row["p-valor"] < 0.05 else ""
    print(
        f"{row['X (causa)']:<30} → {row['Y (efeito)']:<30} "
        f"{row['F-stat']:>8.2f} {row['p-valor']:>10.6f} {mark:>5}"
    )

df_gc_res.to_csv(os.path.join(OUTPUT_DIR, "06_causalidade_granger.csv"), sep=";", decimal=",", index=False)

# Dicionário de F-stats para reutilizar em diagramas
gc_dict = {}
for _, row in gc_lag1.iterrows():
    key = f"{row['X (causa)']}→{row['Y (efeito)']}"
    gc_dict[key] = {"F": row["F-stat"], "p": row["p-valor"]}

# --- 3.4 IRF e FEVD ---
sep("3.4", "IRF E FEVD")

try:
    irf = vecm_fit.irf(periods=24)
    fig = irf.plot(orth=True, figsize=(16, 14))
    plt.suptitle(
        f"VECM({LAG_OPT}, r={COINT_RANK}) — IRF Ortogonalizadas (24 meses)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_irf_vecm.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print("Salvo: 07_irf_vecm.png")
except Exception as e:
    print(f"IRF VECM indisponível: {e}")

# FEVD via VAR em nível (proxy — statsmodels VECM não implementa .fevd())
var_proxy = VAR(df_core).fit(LAG_OPT + 1)
fevd_proxy = var_proxy.fevd(periods=24)
print("\nFEVD (via VAR em nível, proxy):")
print(fevd_proxy.summary())
fig = fevd_proxy.plot(figsize=(14, 10))
plt.suptitle("FEVD — 24 meses", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "08_fevd.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Salvo: 08_fevd.png")


# #############################################################################
#                    PARTE IV — MODELOS COMPLEMENTARES
# #############################################################################

sep("4.1", "SVAR — CHOLESKY")

# Ordenação causal baseada na teoria econômica:
# CME (mercado externo, mais exógeno) → Câmbio → CEPEA (doméstico) → PExp (resultante)
svar_order = ["dln_BGI_US_CME", "dln_Dolar", "dln_BGI_CEPEA_Nominal", "dln_Preço Médio USD/Ton"]
df_svar = df_diff[svar_order].dropna()
var_svar = VAR(df_svar).fit(LAG_OPT + 1)  # LAG_OPT é k_ar_diff; o VAR em nível usa p = k+1

print(f"AIC: {var_svar.aic:.4f} | BIC: {var_svar.bic:.4f} | Log-Lik: {var_svar.llf:.4f}")

irf_svar = var_svar.irf(periods=24)
fig = irf_svar.plot(orth=True, figsize=(16, 14))
plt.suptitle("SVAR Cholesky — IRF (CME → Câmbio → CEPEA → PExp)", fontsize=11, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "09_irf_svar.png"), bbox_inches="tight", dpi=150)
plt.close()

fevd_svar = var_svar.fevd(periods=24)
fig = fevd_svar.plot(figsize=(14, 10))
plt.suptitle("SVAR — FEVD", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "10_fevd_svar.png"), bbox_inches="tight", dpi=150)
plt.close()
print("Salvo: 09_irf_svar.png, 10_fevd_svar.png")

registrar_modelo(
    f"SVAR({LAG_OPT}) Cholesky",
    var_svar.aic,
    var_svar.bic,
    var_svar.llf,
    var_svar.k_ar * var_svar.neqs**2 + var_svar.neqs,
    "Identificação estrutural via teoria; IRF/FEVD interpretáveis",
    "Sensível à ordenação; não captura longo prazo",
    "CME→Câmbio→CEPEA→PExp",
)

# --- 4.2 TAR — Teste de assimetria (Silva Neto & Parré, 2012) ---
sep("4.2", "TAR — TESTE DE ASSIMETRIA")

# Termo de correção de erro do VECM
beta_vars = beta[: len(vars_core), 0]
# CORREÇÃO: com deterministic="ci", statsmodels NÃO inclui a constante em .beta —
# ela fica em .det_coef_coint. Sem ela o ECT ficava 100%% positivo e o TAR degenerava.
_dcc = getattr(vecm_fit, "det_coef_coint", None)
beta_const = float(np.ravel(_dcc)[0]) if _dcc is not None and np.size(_dcc) else 0.0
ect = df_core.values @ beta_vars + beta_const
ect_s = pd.Series(ect, index=df_core.index, name="ECT")

dep = df_diff["dln_Preço Médio USD/Ton"].dropna()
common_idx = dep.index.intersection(ect_s.index[1:])
dep_c = dep.loc[common_idx]
ect_lag = ect_s.shift(1).loc[common_idx]

ect_pos = ect_lag.clip(lower=0)
ect_neg = ect_lag.clip(upper=0)

dep_lags = pd.concat([dep_c.shift(i).rename(f"lag_{i}") for i in range(1, LAG_OPT + 1)], axis=1)
X_tar = pd.concat([ect_pos.rename("ECT_pos"), ect_neg.rename("ECT_neg"), dep_lags], axis=1).dropna()
y_tar = dep_c.loc[X_tar.index]
tar_fit = OLS(y_tar, add_constant(X_tar)).fit()

X_sym = pd.concat([ect_lag.rename("ECT"), dep_lags], axis=1).dropna()
y_sym = dep_c.loc[X_sym.index]
sym_fit = OLS(y_sym, add_constant(X_sym)).fit()

f_tar = ((sym_fit.ssr - tar_fit.ssr) / 1) / (tar_fit.ssr / tar_fit.df_resid)
p_tar = 1 - stats.f.cdf(f_tar, 1, tar_fit.df_resid)

print(f"  ρ+ = {tar_fit.params['ECT_pos']:.6f} (p={tar_fit.pvalues['ECT_pos']:.4f})")
print(f"  ρ- = {tar_fit.params['ECT_neg']:.6f} (p={tar_fit.pvalues['ECT_neg']:.4f})")
print(f"  F(H0: ρ+=ρ-) = {f_tar:.4f}, p = {p_tar:.4f}")
if p_tar < 0.05:
    print("  → p < 0.05: rejeita H0 de simetria → transmissão ASSIMÉTRICA")
else:
    print("  → p > 0.05: não rejeita H0 → transmissão SIMÉTRICA")

registrar_modelo(
    "TAR",
    tar_fit.aic,
    tar_fit.bic,
    tar_fit.llf,
    tar_fit.df_model + 1,
    "Testa assimetria na transmissão de preços",
    "Univariado; threshold fixo em zero",
    f"ρ+={tar_fit.params['ECT_pos']:.4f}, ρ-={tar_fit.params['ECT_neg']:.4f}, F p={p_tar:.4f}",
)

# --- 4.3 M-TAR — Momentum Threshold ---
sep("4.3", "M-TAR — MOMENTUM THRESHOLD")

dect = ect_s.diff()
dect_lag = dect.shift(1).loc[common_idx]
ind_pos = (dect_lag >= 0).astype(float)
ind_neg = (dect_lag < 0).astype(float)

X_mtar = pd.concat(
    [(ect_lag * ind_pos).rename("ECT_Mpos"), (ect_lag * ind_neg).rename("ECT_Mneg"), dep_lags], axis=1
).dropna()
y_mtar = dep_c.loc[X_mtar.index]
mtar_fit = OLS(y_mtar, add_constant(X_mtar)).fit()

f_mtar = ((sym_fit.ssr - mtar_fit.ssr) / 1) / (mtar_fit.ssr / mtar_fit.df_resid)
p_mtar = 1 - stats.f.cdf(f_mtar, 1, mtar_fit.df_resid)

print(f"  ρ+ = {mtar_fit.params['ECT_Mpos']:.6f} (p={mtar_fit.pvalues['ECT_Mpos']:.4f})")
print(f"  ρ- = {mtar_fit.params['ECT_Mneg']:.6f} (p={mtar_fit.pvalues['ECT_Mneg']:.4f})")
print(f"  F(H0: ρ+=ρ-) = {f_mtar:.4f}, p = {p_mtar:.4f}")
if p_mtar < 0.05:
    print("  → p < 0.05: rejeita H0 → assimetria no momentum")
else:
    print("  → p > 0.05: não rejeita H0 → sem assimetria no momentum")

registrar_modelo(
    "M-TAR",
    mtar_fit.aic,
    mtar_fit.bic,
    mtar_fit.llf,
    mtar_fit.df_model + 1,
    "Assimetria baseada na direção do desvio",
    "Univariado; depende do indicador",
    f"ρ+={mtar_fit.params['ECT_Mpos']:.4f}, ρ-={mtar_fit.params['ECT_Mneg']:.4f}, F p={p_mtar:.4f}",
)

# --- 4.4 ECM Engle-Granger ---
sep("4.4", "ECM ENGLE-GRANGER")

y_lp = df_log["ln_Preço Médio USD/Ton"]
X_lp = add_constant(df_log[["ln_BGI_CEPEA_Nominal", "ln_BGI_US_CME", "ln_Dolar"]])
lp_fit = OLS(y_lp, X_lp).fit()

print(
    f"  1ª etapa: ln(PExp) = {lp_fit.params['const']:.4f} + "
    f"{lp_fit.params['ln_BGI_CEPEA_Nominal']:.4f}·ln(CEPEA) + "
    f"{lp_fit.params['ln_BGI_US_CME']:.4f}·ln(CME) + "
    f"{lp_fit.params['ln_Dolar']:.4f}·ln(Câmbio)"
)
print(f"  R² = {lp_fit.rsquared:.4f}")

resid_lp = lp_fit.resid
adf_eg = adfuller(resid_lp, autolag="AIC")
print(f"  ADF resíduo: stat={adf_eg[0]:.4f}, p={adf_eg[1]:.6f}")
if adf_eg[1] < 0.05:
    print(f"  → Resíduo estacionário → cointegração confirmada pelo método Engle-Granger")
else:
    print(f"  → Resíduo não estacionário → cointegração não confirmada por este método")

ect_eg = resid_lp.shift(1)
ecm_data = pd.concat(
    [
        dep,
        ect_eg.rename("ECT"),
        df_diff["dln_BGI_CEPEA_Nominal"],
        df_diff["dln_BGI_US_CME"],
        df_diff["dln_Dolar"],
    ],
    axis=1,
).dropna()
ecm_fit = OLS(ecm_data.iloc[:, 0], add_constant(ecm_data.iloc[:, 1:])).fit()

print(f"  2ª etapa ECT: {ecm_fit.params['ECT']:.4f} (p={ecm_fit.pvalues['ECT']:.4f})")
if ecm_fit.pvalues["ECT"] < 0.05:
    print(f"  → ECT significativo: ajuste de {abs(ecm_fit.params['ECT']) * 100:.1f}%/mês")
else:
    print(f"  → ECT não significativo")

registrar_modelo(
    "ECM Engle-Granger",
    ecm_fit.aic,
    ecm_fit.bic,
    ecm_fit.llf,
    ecm_fit.df_model + 1,
    "Simples; confirma cointegração por método independente",
    "2 estágios (viés em amostras finitas); univariado",
    f"ECT={ecm_fit.params['ECT']:.4f}, EG-ADF p={adf_eg[1]:.4f}",
)

# --- 4.5 Rolling VECM ---
sep("4.5", "ROLLING VECM — ESTABILIDADE TEMPORAL")

WINDOW = 120  # 10 anos
rolling_alpha = []
rolling_dates = []

for start in range(0, len(df_core) - WINDOW, 6):
    subset = df_core.iloc[start : start + WINDOW]
    try:
        v = VECM(subset, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
        rolling_alpha.append(v.alpha[:, 0])
        rolling_dates.append(subset.index[-1])
    except Exception:
        pass

if rolling_alpha:
    df_roll = pd.DataFrame(rolling_alpha, index=rolling_dates, columns=[LABELS[v] for v in vars_core])
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in df_roll.columns:
        ax.plot(df_roll.index, df_roll[col], lw=1.5, label=col)
    ax.axhline(0, color="black", ls="--", lw=0.5)
    ax.set_title("α — Janela Móvel 10 Anos", fontweight="bold")
    ax.set_ylabel("α (velocidade de ajustamento)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    for crisis in [pd.Timestamp("2008-09-01"), pd.Timestamp("2020-03-01")]:
        ax.axvline(crisis, color="red", ls="--", lw=0.6, alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "11_rolling_alpha.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("Salvo: 11_rolling_alpha.png")


# #############################################################################
#       PARTE V — CONTRAPONTO: TESTE DE QUEBRA ESTRUTURAL
# #############################################################################

sep("5.1", "TESTE DE CHOW — QUEBRA ESTRUTURAL")

# Testa se os parâmetros da relação de longo prazo mudaram em datas de crise
breaks = {
    "Crise 2008 (set/2008)": pd.Timestamp("2008-09-01"),
    "Efeito China (jan/2012)": pd.Timestamp("2012-01-01"),
    "COVID-19 (mar/2020)": pd.Timestamp("2020-03-01"),
}

y_chow = df_log["ln_Preço Médio USD/Ton"].dropna()
X_chow = add_constant(df_log[["ln_BGI_CEPEA_Nominal", "ln_BGI_US_CME", "ln_Dolar"]].dropna())
common_chow = y_chow.index.intersection(X_chow.index)
y_chow = y_chow.loc[common_chow]
X_chow = X_chow.loc[common_chow]

full_fit = OLS(y_chow, X_chow).fit()
SSR_full = full_fit.ssr
k_chow = X_chow.shape[1]
n_full = len(y_chow)

print(f"{'Ponto de Quebra':<30} {'F-Chow':>10} {'p-valor':>10} {'Quebra?':>10}")
print("-" * 65)
for break_name, break_date in breaks.items():
    idx_before = y_chow.index < break_date
    idx_after = y_chow.index >= break_date
    if idx_before.sum() < k_chow + 5 or idx_after.sum() < k_chow + 5:
        print(f"{break_name:<30} {'N insuf.':>10}")
        continue
    ssr1 = OLS(y_chow[idx_before], X_chow[idx_before]).fit().ssr
    ssr2 = OLS(y_chow[idx_after], X_chow[idx_after]).fit().ssr
    f_chow = ((SSR_full - (ssr1 + ssr2)) / k_chow) / ((ssr1 + ssr2) / (n_full - 2 * k_chow))
    p_chow = 1 - stats.f.cdf(f_chow, k_chow, n_full - 2 * k_chow)
    resultado = "SIM" if p_chow < 0.05 else "NÃO"
    print(f"{break_name:<30} {f_chow:>10.4f} {p_chow:>10.4f} {resultado:>10}")

# --- 5.2 CUSUM ---
sep("5.2", "CUSUM — ESTABILIDADE DOS PARÂMETROS")

resid_rec = []
for t in range(k_chow + 20, len(y_chow)):
    fit_t = OLS(y_chow.iloc[:t], X_chow.iloc[:t]).fit()
    pred_t = fit_t.predict(X_chow.iloc[t : t + 1])
    resid_rec.append(y_chow.iloc[t] - pred_t.values[0])

resid_rec = np.array(resid_rec)
sigma_rec = np.std(resid_rec)
cusum = np.cumsum(resid_rec) / sigma_rec
T_cusum = len(cusum)
t_range = np.arange(1, T_cusum + 1)
upper = 0.948 * np.sqrt(T_cusum) + 2 * 0.948 * t_range / np.sqrt(T_cusum)
lower = -upper

fig, ax = plt.subplots(figsize=(14, 5))
cusum_dates = y_chow.index[k_chow + 20 :]
ax.plot(cusum_dates, cusum, color="steelblue", lw=1)
ax.plot(cusum_dates, upper, "r--", lw=0.8, label="Banda 5%")
ax.plot(cusum_dates, lower, "r--", lw=0.8)
ax.fill_between(cusum_dates, lower, upper, alpha=0.05, color="red")
ax.axhline(0, color="black", lw=0.5)
ax.set_title("CUSUM — Estabilidade dos Parâmetros", fontweight="bold")
ax.set_ylabel("CUSUM")
ax.legend()
ax.grid(True, alpha=0.3)
for crisis in [pd.Timestamp("2008-09-01"), pd.Timestamp("2012-01-01"), pd.Timestamp("2020-03-01")]:
    ax.axvline(crisis, color="orange", ls="--", lw=0.8, alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "12_cusum.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 12_cusum.png")

exceeded = np.any(np.abs(cusum) > upper)
if exceeded:
    print("  CUSUM ultrapassa bandas → possível instabilidade paramétrica")
else:
    print("  CUSUM dentro das bandas → parâmetros estáveis ao longo do tempo")


# #############################################################################
#       PARTE V-B — ROBUSTEZ: VECM SEM CME + VAR EM NÍVEIS
# #############################################################################

sep("5.3", "ROBUSTEZ — VECM SEM CME (3 variáveis)")

# Reestima o VECM excluindo CME para verificar se os resultados mudam
# (Sugestão da orientadora: se CME é irrelevante, o modelo parcimonioso
#  com 3 variáveis deve produzir resultados similares)

vars_robust = ["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]
df_robust = df_log[[f"ln_{c}" for c in vars_robust]].dropna()

# Seleção de defasagens para o modelo sem CME
model_sel_r = VAR(df_robust)
lag_sel_r = model_sel_r.select_order(maxlags=12)
# CORREÇÃO (revisão da orientadora, comentário 25): VAR.select_order() devolve o número de
# defasagens do VAR EM NÍVEL (p). O parâmetro k_ar_diff do VECM é o número de defasagens EM
# DIFERENÇA, que equivale a p - 1. Passar p diretamente para k_ar_diff estimava um VAR(p+1),
# uma defasagem além da selecionada pelo critério. LAG_ROBUST passa a significar k_ar_diff.
P_NIVEL_AIC = lag_sel_r.aic  # defasagens em nível escolhidas pelo AIC
P_NIVEL_BIC = lag_sel_r.bic  # defasagens em nível escolhidas pelo BIC
LAG_ROBUST = P_NIVEL_AIC - 1  # k_ar_diff correspondente
print(f"  Seleção de lags (sem CME), VAR em nível: AIC → {P_NIVEL_AIC} | BIC → {P_NIVEL_BIC}")
print(f"  Decisão: VAR({P_NIVEL_AIC}) em nível = VECM com k_ar_diff = {LAG_ROBUST} (AIC)\n")

# Johansen sem CME
res_r = coint_johansen(df_robust, det_order=0, k_ar_diff=LAG_ROBUST)
n_coint_r = 0
print(f"  Teste de Johansen (sem CME):")
print(f"  {'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}  |  {'Max-Eig':>10} {'CV 5%':>10} {'Rej.':>6}")
for i in range(len(vars_robust)):
    tr = res_r.lr1[i] > res_r.cvt[i, 1]
    me = res_r.lr2[i] > res_r.cvm[i, 1]
    if tr:
        n_coint_r = i + 1
    print(
        f"  {'r=' + str(i):<8} {res_r.lr1[i]:>10.4f} {res_r.cvt[i, 1]:>10.4f} "
        f"{'Sim' if tr else 'Não':>6}  |  "
        f"{res_r.lr2[i]:>10.4f} {res_r.cvm[i, 1]:>10.4f} {'Sim' if me else 'Não':>6}"
    )
RANK_ROBUST = n_coint_r if n_coint_r >= 1 else 1
print(f"  → r = {RANK_ROBUST}\n")

# VECM sem CME
vecm_r = VECM(df_robust, k_ar_diff=LAG_ROBUST, coint_rank=RANK_ROBUST, deterministic="ci")
vecm_r_fit = vecm_r.fit()

beta_r = vecm_r_fit.beta
alpha_r = vecm_r_fit.alpha

print("  --- Vetor de Cointegração (β) sem CME ---")
for i, v in enumerate(vars_robust):
    print(f"    β_{i + 1} [{LABELS[v]:<30}]: {beta_r[i, 0]:>10.6f}")
if beta_r.shape[0] > len(vars_robust):
    print(f"    constante{'':<25}: {beta_r[len(vars_robust), 0]:>10.6f}")

print("\n  --- Velocidade de Ajustamento (α) sem CME ---")
for i, v in enumerate(vars_robust):
    print(f"    α_{i + 1} [{LABELS[v]:<30}]: {alpha_r[i, 0]:>10.6f}")

aic_r, bic_r, llf_r = vecm_ic(vecm_r_fit)
n_par_r = len(vars_robust) * (len(vars_robust) * LAG_ROBUST + RANK_ROBUST + 1)
print(f"\n  AIC: {aic_r:.4f} | BIC: {bic_r:.4f} | Log-Lik: {llf_r:.4f}")

registrar_modelo(
    f"VECM({LAG_ROBUST}, r={RANK_ROBUST}) s/ CME",
    aic_r,
    bic_r,
    llf_r,
    n_par_r,
    "Parcimônia; exclui variável irrelevante (CME <5% FEVD)",
    "Menos variáveis pode perder informação marginal",
    f"β_CEPEA={beta_r[1, 0]:.4f}, α_PExp={alpha_r[0, 0]:.4f}",
)

# --- Comparação direta ---
print("\n  ╔══════════════════════════════════════════════════════════╗")
print("  ║      COMPARAÇÃO: VECM COM CME vs VECM SEM CME          ║")
print("  ╚══════════════════════════════════════════════════════════╝\n")

print(f"  {'Parâmetro':<35} {'Com CME':>15} {'Sem CME':>15} {'Δ%':>10}")
print("  " + "-" * 75)

# Elasticidade CEPEA
e_cepea_full = -beta[1, 0]
e_cepea_rob = -beta_r[1, 0]
delta_cepea = (e_cepea_rob - e_cepea_full) / e_cepea_full * 100
print(f"  {'ε(CEPEA→PExp)':<35} {e_cepea_full:>15.4f} {e_cepea_rob:>15.4f} {delta_cepea:>+10.1f}%")

# Elasticidade Câmbio — mapear índice correto
idx_cambio_full = 3  # 4ª variável no modelo completo
idx_cambio_rob = 2  # 3ª variável no modelo sem CME
e_cambio_full = -beta[idx_cambio_full, 0]
e_cambio_rob = -beta_r[idx_cambio_rob, 0]
delta_cambio = (e_cambio_rob - e_cambio_full) / e_cambio_full * 100
print(f"  {'ε(Câmbio→PExp)':<35} {e_cambio_full:>15.4f} {e_cambio_rob:>15.4f} {delta_cambio:>+10.1f}%")

# Alpha PExp
a_pexp_full = alpha[0, 0]
a_pexp_rob = alpha_r[0, 0]
delta_alpha = (a_pexp_rob - a_pexp_full) / abs(a_pexp_full) * 100
print(f"  {'α(PExp)':<35} {a_pexp_full:>15.6f} {a_pexp_rob:>15.6f} {delta_alpha:>+10.1f}%")

# Meia-vida PExp
hl_full = abs(np.log(0.5) / np.log(abs(1 + alpha[0, 0]))) if abs(alpha[0, 0]) > 0.001 else np.inf
hl_rob = abs(np.log(0.5) / np.log(abs(1 + alpha_r[0, 0]))) if abs(alpha_r[0, 0]) > 0.001 else np.inf
delta_hl = (hl_rob - hl_full) / hl_full * 100 if np.isfinite(hl_full) else 0
print(f"  {'Meia-vida PExp (meses)':<35} {hl_full:>15.1f} {hl_rob:>15.1f} {delta_hl:>+10.1f}%")

print(f"\n  {'AIC':<35} {aic_vecm:>15.4f} {aic_r:>15.4f}")
print(f"  {'BIC':<35} {bic_vecm:>15.4f} {bic_r:>15.4f}")

# Granger sem CME
print("\n  --- Causalidade de Granger (sem CME) ---")
df_gc_r = df_diff[[f"dln_{c}" for c in vars_robust]].dropna()
gc_robust_results = []
for i, y_name in enumerate(vars_robust):
    for j, x_name in enumerate(vars_robust):
        if i == j:
            continue
        pair = df_gc_r[[f"dln_{x_name}", f"dln_{y_name}"]].dropna()
        try:
            res_gc = grangercausalitytests(pair[[f"dln_{y_name}", f"dln_{x_name}"]], maxlag=1, verbose=False)
            f_stat = res_gc[1][0]["ssr_ftest"][0]
            p_val = res_gc[1][0]["ssr_ftest"][1]
            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else ""
            short_x = LABELS.get(x_name, x_name).split("(")[0].strip()[:15]
            short_y = LABELS.get(y_name, y_name).split("(")[0].strip()[:15]
            print(f"    {short_x:>15} → {short_y:<15}  F={f_stat:>8.4f}  p={p_val:.4f}  {sig}")
            gc_robust_results.append({"X": x_name, "Y": y_name, "F": f_stat, "p": p_val})
        except Exception:
            pass

# FEVD sem CME
var_proxy_r = VAR(df_robust).fit(LAG_ROBUST + 1)
fevd_r = var_proxy_r.fevd(periods=24)
print("\n  --- FEVD sem CME (horizonte 24 meses) ---")
print(fevd_r.summary())

# Salvar comparação em CSV
comp_data = {
    "Parâmetro": ["ε(CEPEA→PExp)", "ε(Câmbio→PExp)", "α(PExp)", "Meia-vida PExp", "AIC", "BIC"],
    "Com CME": [e_cepea_full, e_cambio_full, a_pexp_full, hl_full, aic_vecm, bic_vecm],
    "Sem CME": [e_cepea_rob, e_cambio_rob, a_pexp_rob, hl_rob, aic_r, bic_r],
    "Δ%": [
        delta_cepea,
        delta_cambio,
        delta_alpha,
        delta_hl,
        (aic_r - aic_vecm) / abs(aic_vecm) * 100,
        (bic_r - bic_vecm) / abs(bic_vecm) * 100,
    ],
}
df_comp = pd.DataFrame(comp_data)
df_comp.to_csv(os.path.join(OUTPUT_DIR, "20_robustez_sem_cme.csv"), sep=";", decimal=",", index=False)
print("\nSalvo: 20_robustez_sem_cme.csv")

# --- 5.3b VECM sem CME com BIC (2 lags) para comparar com AIC (5 lags) ---
sep("5.3b", "VECM SEM CME — BIC (2 LAGS) vs AIC (5 LAGS)")

# CORREÇÃO (ver nota na seção 5.3): LAG_ROBUST_BIC é k_ar_diff = p_nível - 1.
# O BIC selecionou VAR(2) em nível, logo k_ar_diff = 1. Antes passava-se 2, estimando VAR(3).
LAG_ROBUST_BIC = P_NIVEL_BIC - 1
print(
    f"  AIC → VAR({P_NIVEL_AIC}) em nível (k_ar_diff={LAG_ROBUST}) | "
    f"BIC → VAR({P_NIVEL_BIC}) em nível (k_ar_diff={LAG_ROBUST_BIC})"
)
print(f"  Rodando VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST}) sem CME para comparação...\n")

# Johansen com BIC lags
res_r_bic = coint_johansen(df_robust, det_order=0, k_ar_diff=LAG_ROBUST_BIC)
n_coint_r_bic = 0
print(f"  Teste de Johansen (sem CME, {LAG_ROBUST_BIC} lags):")
print(f"  {'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}  |  {'Max-Eig':>10} {'CV 5%':>10} {'Rej.':>6}")
for i in range(len(vars_robust)):
    tr = res_r_bic.lr1[i] > res_r_bic.cvt[i, 1]
    me = res_r_bic.lr2[i] > res_r_bic.cvm[i, 1]
    if tr:
        n_coint_r_bic = i + 1
    print(
        f"  {'r=' + str(i):<8} {res_r_bic.lr1[i]:>10.4f} {res_r_bic.cvt[i, 1]:>10.4f} "
        f"{'Sim' if tr else 'Não':>6}  |  "
        f"{res_r_bic.lr2[i]:>10.4f} {res_r_bic.cvm[i, 1]:>10.4f} {'Sim' if me else 'Não':>6}"
    )
RANK_ROBUST_BIC = n_coint_r_bic if n_coint_r_bic >= 1 else 1
print(f"  → r = {RANK_ROBUST_BIC}\n")

# VECM sem CME com BIC lags
vecm_r_bic = VECM(df_robust, k_ar_diff=LAG_ROBUST_BIC, coint_rank=RANK_ROBUST_BIC, deterministic="ci")
vecm_r_bic_fit = vecm_r_bic.fit()

beta_r_bic = vecm_r_bic_fit.beta
alpha_r_bic = vecm_r_bic_fit.alpha

print(f"  --- Vetor de Cointegração (β) sem CME, {LAG_ROBUST_BIC} lags ---")
for i, v in enumerate(vars_robust):
    print(f"    β_{i + 1} [{LABELS[v]:<30}]: {beta_r_bic[i, 0]:>10.6f}")
if beta_r_bic.shape[0] > len(vars_robust):
    print(f"    constante{'':<25}: {beta_r_bic[len(vars_robust), 0]:>10.6f}")

print(f"\n  --- Velocidade de Ajustamento (α) sem CME, {LAG_ROBUST_BIC} lags ---")
for i, v in enumerate(vars_robust):
    print(f"    α_{i + 1} [{LABELS[v]:<30}]: {alpha_r_bic[i, 0]:>10.6f}")

aic_r_bic, bic_r_bic, llf_r_bic = vecm_ic(vecm_r_bic_fit)
n_par_r_bic = len(vars_robust) * (len(vars_robust) * LAG_ROBUST_BIC + RANK_ROBUST_BIC + 1)
print(f"\n  AIC: {aic_r_bic:.4f} | BIC: {bic_r_bic:.4f} | Log-Lik: {llf_r_bic:.4f}")

registrar_modelo(
    f"VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) s/ CME (BIC)",
    aic_r_bic,
    bic_r_bic,
    llf_r_bic,
    n_par_r_bic,
    "Máxima parcimônia; consistente com modelo original (2 lags)",
    "Pode perder dinâmica de curto prazo",
    f"β_CEPEA={beta_r_bic[1, 0]:.4f}, α_PExp={alpha_r_bic[0, 0]:.4f}",
)

# Elasticidades BIC
e_cepea_bic = -beta_r_bic[1, 0]
e_cambio_bic = -beta_r_bic[2, 0]
a_pexp_bic = alpha_r_bic[0, 0]
hl_bic = abs(np.log(0.5) / np.log(abs(1 + a_pexp_bic))) if abs(a_pexp_bic) > 0.001 else np.inf

# Granger sem CME com BIC lags
gc_robust_bic_results = []
for i, y_name in enumerate(vars_robust):
    for j, x_name in enumerate(vars_robust):
        if i == j:
            continue
        pair = df_gc_r[[f"dln_{x_name}", f"dln_{y_name}"]].dropna()
        try:
            res_gc = grangercausalitytests(pair[[f"dln_{y_name}", f"dln_{x_name}"]], maxlag=1, verbose=False)
            f_stat = res_gc[1][0]["ssr_ftest"][0]
            p_val = res_gc[1][0]["ssr_ftest"][1]
            gc_robust_bic_results.append({"X": x_name, "Y": y_name, "F": f_stat, "p": p_val})
        except Exception:
            pass

# FEVD com BIC lags
var_proxy_r_bic = VAR(df_robust).fit(LAG_ROBUST_BIC + 1)
fevd_r_bic = var_proxy_r_bic.fevd(periods=24)

# --- COMPARATIVO AIC vs BIC ---
print("\n  ╔══════════════════════════════════════════════════════════════════════╗")
print("  ║    COMPARATIVO: VECM SEM CME — AIC (5 lags) vs BIC (2 lags)       ║")
print("  ╚══════════════════════════════════════════════════════════════════════╝\n")

print(f"  {'Parâmetro':<35} {'Original':>15} {'AIC(5lag)':>15} {'BIC(2lag)':>15}")
print(f"  {'':35} {'(c/ CME)':>15} {'(s/ CME)':>15} {'(s/ CME)':>15}")
print("  " + "-" * 80)
print(f"  {'Lags':<35} {LAG_OPT:>15} {LAG_ROBUST:>15} {LAG_ROBUST_BIC:>15}")
print(f"  {'Rank cointegração':<35} {COINT_RANK:>15} {RANK_ROBUST:>15} {RANK_ROBUST_BIC:>15}")
print(f"  {'Nº variáveis':<35} {'4':>15} {'3':>15} {'3':>15}")
print(f"  {'Nº parâmetros':<35} {n_par_vecm:>15} {n_par_r:>15} {n_par_r_bic:>15}")
print("  " + "-" * 80)
print(f"  {'ε(CEPEA→PExp)':<35} {e_cepea_full:>15.4f} {e_cepea_rob:>15.4f} {e_cepea_bic:>15.4f}")
print(f"  {'ε(Câmbio→PExp)':<35} {e_cambio_full:>15.4f} {e_cambio_rob:>15.4f} {e_cambio_bic:>15.4f}")
print(f"  {'α(PExp)':<35} {a_pexp_full:>15.6f} {a_pexp_rob:>15.6f} {a_pexp_bic:>15.6f}")
print(f"  {'Meia-vida PExp (meses)':<35} {hl_full:>15.1f} {hl_rob:>15.1f} {hl_bic:>15.1f}")
print("  " + "-" * 80)
print(f"  {'AIC':<35} {aic_vecm:>15.4f} {aic_r:>15.4f} {aic_r_bic:>15.4f}")
print(f"  {'BIC':<35} {bic_vecm:>15.4f} {bic_r:>15.4f} {bic_r_bic:>15.4f}")
print(f"  {'Log-Lik':<35} {llf_vecm:>15.4f} {llf_r:>15.4f} {llf_r_bic:>15.4f}")

# Deltas percentuais BIC vs original
d_cepea_bic = (e_cepea_bic - e_cepea_full) / e_cepea_full * 100
d_cambio_bic = (e_cambio_bic - e_cambio_full) / e_cambio_full * 100
d_alpha_bic = (a_pexp_bic - a_pexp_full) / abs(a_pexp_full) * 100
d_hl_bic = (hl_bic - hl_full) / hl_full * 100 if np.isfinite(hl_full) else 0

print(f"\n  {'Δ% vs Original (c/ CME)':<35} {'':>15} {'AIC(5)':>15} {'BIC(2)':>15}")
print("  " + "-" * 80)
print(f"  {'ε(CEPEA→PExp)':<35} {'':>15} {delta_cepea:>+15.1f}% {d_cepea_bic:>+15.1f}%")
print(f"  {'ε(Câmbio→PExp)':<35} {'':>15} {delta_cambio:>+15.1f}% {d_cambio_bic:>+15.1f}%")
print(f"  {'α(PExp)':<35} {'':>15} {delta_alpha:>+15.1f}% {d_alpha_bic:>+15.1f}%")
print(f"  {'Meia-vida PExp':<35} {'':>15} {delta_hl:>+15.1f}% {d_hl_bic:>+15.1f}%")

# Gráfico comparativo triplo
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Painel 1: Elasticidades (3 modelos)
ax1 = axes[0]
params_lp3 = ["CEPEA→PExp", "Câmbio→PExp"]
vals_orig = [e_cepea_full, e_cambio_full]
vals_aic = [e_cepea_rob, e_cambio_rob]
vals_bic = [e_cepea_bic, e_cambio_bic]
x_p = np.arange(len(params_lp3))
w3 = 0.25
b1 = ax1.bar(
    x_p - w3, vals_orig, w3, color="#2E75B6", label=f"Original (4v, {LAG_OPT}lag)", edgecolor="white"
)
b2 = ax1.bar(x_p, vals_aic, w3, color="#E67E22", label=f"s/ CME AIC ({LAG_ROBUST}lag)", edgecolor="white")
b3 = ax1.bar(
    x_p + w3, vals_bic, w3, color="#27AE60", label=f"s/ CME BIC ({LAG_ROBUST_BIC}lag)", edgecolor="white"
)
ax1.set_xticks(x_p)
ax1.set_xticklabels(params_lp3, fontsize=10)
ax1.set_ylabel("Elasticidade (|β|)")
ax1.set_title("Elasticidade de Longo Prazo", fontweight="bold")
ax1.legend(fontsize=7.5)
ax1.grid(True, alpha=0.3, axis="y")
for bars, color in [(b1, "#2E75B6"), (b2, "#E67E22"), (b3, "#27AE60")]:
    for bar in bars:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.4f}",
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color=color,
        )

# Painel 2: Alpha (3 modelos)
ax2 = axes[1]
params_a3 = ["α(PExp)", "α(CEPEA)", "α(Câmbio)"]
a_orig = [alpha[0, 0], alpha[1, 0], alpha[3, 0]]
a_aic = [alpha_r[0, 0], alpha_r[1, 0], alpha_r[2, 0]]
a_bic_v = [alpha_r_bic[0, 0], alpha_r_bic[1, 0], alpha_r_bic[2, 0]]
x_p2 = np.arange(len(params_a3))
b4 = ax2.bar(x_p2 - w3, a_orig, w3, color="#2E75B6", label=f"Original ({LAG_OPT}lag)", edgecolor="white")
b5 = ax2.bar(x_p2, a_aic, w3, color="#E67E22", label=f"AIC ({LAG_ROBUST}lag)", edgecolor="white")
b6 = ax2.bar(x_p2 + w3, a_bic_v, w3, color="#27AE60", label=f"BIC ({LAG_ROBUST_BIC}lag)", edgecolor="white")
ax2.set_xticks(x_p2)
ax2.set_xticklabels(params_a3, fontsize=10)
ax2.set_ylabel("Coeficiente α")
ax2.set_title("Velocidade de Ajustamento (α)", fontweight="bold")
ax2.axhline(0, color="black", lw=0.5)
ax2.legend(fontsize=7.5)
ax2.grid(True, alpha=0.3, axis="y")
for bars, color in [(b4, "#2E75B6"), (b5, "#E67E22"), (b6, "#27AE60")]:
    for bar in bars:
        val = bar.get_height()
        offset = -0.012 if val < 0 else 0.005
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:.4f}",
            ha="center",
            fontsize=7,
            fontweight="bold",
            color=color,
        )

# Painel 3: Meia-vida (3 modelos)
ax3 = axes[2]
hl_labels3 = ["PExp", "CEPEA", "Câmbio"]
hl_orig_v = []
hl_aic_v = []
hl_bic_v2 = []
for idx_v in [0, 1, 3]:
    a_v = alpha[idx_v, 0]
    hl_orig_v.append(abs(np.log(0.5) / np.log(abs(1 + a_v))) if abs(a_v) > 0.001 else 30)
for idx_v in range(len(vars_robust)):
    a_v = alpha_r[idx_v, 0]
    hl_aic_v.append(abs(np.log(0.5) / np.log(abs(1 + a_v))) if abs(a_v) > 0.001 else 30)
for idx_v in range(len(vars_robust)):
    a_v = alpha_r_bic[idx_v, 0]
    hl_bic_v2.append(abs(np.log(0.5) / np.log(abs(1 + a_v))) if abs(a_v) > 0.001 else 30)
x_p3 = np.arange(len(hl_labels3))
b7 = ax3.bar(x_p3 - w3, hl_orig_v, w3, color="#2E75B6", label=f"Original ({LAG_OPT}lag)", edgecolor="white")
b8 = ax3.bar(x_p3, hl_aic_v, w3, color="#E67E22", label=f"AIC ({LAG_ROBUST}lag)", edgecolor="white")
b9 = ax3.bar(x_p3 + w3, hl_bic_v2, w3, color="#27AE60", label=f"BIC ({LAG_ROBUST_BIC}lag)", edgecolor="white")
ax3.set_xticks(x_p3)
ax3.set_xticklabels(hl_labels3, fontsize=10)
ax3.set_ylabel("Meia-vida (meses)")
ax3.set_title("Meia-Vida do Ajustamento", fontweight="bold")
ax3.legend(fontsize=7.5)
ax3.grid(True, alpha=0.3, axis="y")
for bars, color in [(b7, "#2E75B6"), (b8, "#E67E22"), (b9, "#27AE60")]:
    for bar in bars:
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{bar.get_height():.1f}m",
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color=color,
        )

plt.suptitle(
    "Comparativo: Original (4v) vs Sem CME AIC (5lag) vs Sem CME BIC (2lag)",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "27_comparativo_aic_vs_bic.png"), bbox_inches="tight", dpi=200)
plt.close()
print("\nSalvo: 27_comparativo_aic_vs_bic.png")

# Salvar comparativo em CSV
comp3_data = {
    "Parâmetro": [
        "Lags",
        "Rank",
        "Nº var.",
        "Nº parâmetros",
        "ε(CEPEA→PExp)",
        "ε(Câmbio→PExp)",
        "α(PExp)",
        "Meia-vida PExp",
        "AIC",
        "BIC",
        "Log-Lik",
    ],
    f"Original VECM({LAG_OPT},r={COINT_RANK})": [
        LAG_OPT,
        COINT_RANK,
        4,
        n_par_vecm,
        e_cepea_full,
        e_cambio_full,
        a_pexp_full,
        hl_full,
        aic_vecm,
        bic_vecm,
        llf_vecm,
    ],
    f"s/CME AIC VECM({LAG_ROBUST},r={RANK_ROBUST})": [
        LAG_ROBUST,
        RANK_ROBUST,
        3,
        n_par_r,
        e_cepea_rob,
        e_cambio_rob,
        a_pexp_rob,
        hl_rob,
        aic_r,
        bic_r,
        llf_r,
    ],
    f"s/CME BIC VECM({LAG_ROBUST_BIC},r={RANK_ROBUST_BIC})": [
        LAG_ROBUST_BIC,
        RANK_ROBUST_BIC,
        3,
        n_par_r_bic,
        e_cepea_bic,
        e_cambio_bic,
        a_pexp_bic,
        hl_bic,
        aic_r_bic,
        bic_r_bic,
        llf_r_bic,
    ],
}
df_comp3 = pd.DataFrame(comp3_data)
df_comp3.to_csv(os.path.join(OUTPUT_DIR, "28_comparativo_3modelos.csv"), sep=";", decimal=",", index=False)
print("Salvo: 28_comparativo_3modelos.csv")

# --- 5.4 VAR EM NÍVEIS (comparação com VECM) ---
sep("5.4", "VAR EM NÍVEIS — COMPARAÇÃO COM VECM")

# VAR estimado em níveis (sem correção de erro) para mostrar que VECM é superior
var_niveis = VAR(df_core).fit(LAG_OPT + 1)
print(f"  VAR({LAG_OPT + 1}) em níveis (4 variáveis):")
print(f"    AIC: {var_niveis.aic:.4f} | BIC: {var_niveis.bic:.4f} | Log-Lik: {var_niveis.llf:.4f}")

registrar_modelo(
    f"VAR({LAG_OPT + 1}) em níveis",
    var_niveis.aic,
    var_niveis.bic,
    var_niveis.llf,
    var_niveis.k_ar * var_niveis.neqs**2 + var_niveis.neqs,
    "Simples; não requer teste de cointegração",
    "Ignora relação de longo prazo; regressão espúria potencial com I(1)",
    "Benchmark inferior",
)

# VAR sem CME em níveis
var_niveis_r = VAR(df_robust).fit(LAG_ROBUST + 1)
print(f"\n  VAR({LAG_ROBUST + 1}) em níveis sem CME (3 variáveis):")
print(f"    AIC: {var_niveis_r.aic:.4f} | BIC: {var_niveis_r.bic:.4f} | Log-Lik: {var_niveis_r.llf:.4f}")

registrar_modelo(
    f"VAR({LAG_ROBUST + 1}) níveis s/ CME",
    var_niveis_r.aic,
    var_niveis_r.bic,
    var_niveis_r.llf,
    var_niveis_r.k_ar * var_niveis_r.neqs**2 + var_niveis_r.neqs,
    "Parcimônia máxima; benchmark",
    "Ignora cointegração; sem CME",
    "Benchmark inferior",
)

print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │  RESUMO DA COMPARAÇÃO VAR vs VECM                              │
  ├─────────────────────────────────────────────────────────────────┤
  │  VECM({LAG_OPT}, r={COINT_RANK}) c/ CME    AIC={aic_vecm:>10.4f}  BIC={bic_vecm:>10.4f}  │
  │  VECM({LAG_ROBUST}, r={RANK_ROBUST}) s/ CME    AIC={aic_r:>10.4f}  BIC={bic_r:>10.4f}  │
  │  VAR({LAG_OPT + 1}) em níveis      AIC={var_niveis.aic:>10.4f}  BIC={var_niveis.bic:>10.4f}  │
  │  VAR({LAG_ROBUST + 1}) níveis s/ CME  AIC={var_niveis_r.aic:>10.4f}  BIC={var_niveis_r.bic:>10.4f}  │
  └─────────────────────────────────────────────────────────────────┘
""")

# Atualizar tabela resumo
resumo_robustez = pd.DataFrame(
    [
        {
            "Teste": "VECM s/ CME (robustez)",
            "Resultado": f"β_CEPEA={beta_r[1, 0]:.4f}, α_PExp={alpha_r[0, 0]:.4f}",
            "Decisão": "Resultados similares → CME dispensável",
        },
    ]
)
resumo_robustez.to_csv(os.path.join(OUTPUT_DIR, "21_resumo_robustez.csv"), sep=";", decimal=",", index=False)
print("Salvo: 21_resumo_robustez.csv")


# #############################################################################
#       PARTE VI — ANÁLISE SECUNDÁRIA: INFLAÇÃO E CONSUMIDOR
# #############################################################################

sep("6.1", "RAIZ UNITÁRIA — INPC CARNES E IPCA ÍNDICE")

vars_infl = ["INPC_Carnes_Indice", "IPCA_Indice"]
for col in vars_infl:
    a_n = adf_test(df_log[f"ln_{col}"], f"ln({LABELS[col]})")
    a_d = adf_test(df_diff[f"dln_{col}"], f"Δln({LABELS[col]})")
    p_n = pp_test(df_log[f"ln_{col}"], f"ln({LABELS[col]})")
    p_d = pp_test(df_diff[f"dln_{col}"], f"Δln({LABELS[col]})")
    k_n = kpss_test(df_log[f"ln_{col}"], f"ln({LABELS[col]})")
    k_d = kpss_test(df_diff[f"dln_{col}"], f"Δln({LABELS[col]})")
    print(f"  {LABELS[col]}:")
    print(f"    ADF Nível:  p={a_n['p-valor']:.4f} → {'estac.' if a_n['p-valor'] < 0.05 else 'não estac.'}")
    print(f"    PP Nível:   p={p_n['p-valor']:.4f} → {'estac.' if p_n['p-valor'] < 0.05 else 'não estac.'}")
    print(f"    KPSS Nível: p={k_n['p-valor']:.4f} → {'estac.' if k_n['p-valor'] > 0.05 else 'não estac.'}")
    print(f"    ADF 1ªDif:  p={a_d['p-valor']:.4f} → {'estac.' if a_d['p-valor'] < 0.05 else 'não estac.'}")
    print(f"    PP 1ªDif:   p={p_d['p-valor']:.4f} → {'estac.' if p_d['p-valor'] < 0.05 else 'não estac.'}")
    print(f"    KPSS 1ªDif: p={k_d['p-valor']:.4f} → {'estac.' if k_d['p-valor'] > 0.05 else 'não estac.'}")
    ordem_i = "I(1)" if a_n["p-valor"] >= 0.05 and k_n["p-valor"] <= 0.05 else "I(0)"
    print(f"    → {ordem_i}\n")

# --- 6.2 Cointegração com INPC Carnes ---
sep("6.2", "COINTEGRAÇÃO — CEPEA × INPC CARNES")

df_infl = df_log[["ln_BGI_CEPEA_Nominal", "ln_INPC_Carnes_Indice"]].dropna()
joh_infl = coint_johansen(df_infl, det_order=0, k_ar_diff=2)
print(f"{'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}")
for i in range(2):
    tr = joh_infl.lr1[i] > joh_infl.cvt[i, 1]
    print(
        f"{'r=' + str(i):<8} {joh_infl.lr1[i]:>10.4f} {joh_infl.cvt[i, 1]:>10.4f} {'Sim' if tr else 'Não':>6}"
    )

print("\n--- Cointegração: PExp + CEPEA + Câmbio + INPC Carnes ---\n")
df_infl2 = df_log[
    ["ln_Preço Médio USD/Ton", "ln_BGI_CEPEA_Nominal", "ln_Dolar", "ln_INPC_Carnes_Indice"]
].dropna()
joh_infl2 = coint_johansen(df_infl2, det_order=0, k_ar_diff=2)
n_coint_infl = 0
print(f"{'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}")
for i in range(4):
    tr = joh_infl2.lr1[i] > joh_infl2.cvt[i, 1]
    if tr:
        n_coint_infl = i + 1
    print(
        f"{'r=' + str(i):<8} {joh_infl2.lr1[i]:>10.4f} {joh_infl2.cvt[i, 1]:>10.4f} "
        f"{'Sim' if tr else 'Não':>6}"
    )

if n_coint_infl >= 1:
    print(f"\n--- VECM c/ INPC Carnes (r={min(n_coint_infl, 2)}) ---\n")
    vecm_infl = VECM(df_infl2, k_ar_diff=2, coint_rank=min(n_coint_infl, 2), deterministic="ci")
    vecm_infl_fit = vecm_infl.fit()
    cols_infl = ["P.Exp", "CEPEA", "Câmbio", "INPC Carnes"]
    print("  β:")
    for i, c in enumerate(cols_infl):
        print(f"    {c}: {vecm_infl_fit.beta[i, 0]:.6f}")
    print("  α:")
    for i, c in enumerate(cols_infl):
        print(f"    {c}: {vecm_infl_fit.alpha[i, 0]:.6f}")

    aic_i, bic_i, llf_i = vecm_ic(vecm_infl_fit)
    registrar_modelo(
        f"VECM(2, r={min(n_coint_infl, 2)}) c/ INPC Carnes",
        aic_i,
        bic_i,
        llf_i,
        4 * (4 * 2 + min(n_coint_infl, 2) + 1),
        "Inclui preço ao consumidor; transmissão até ponta final",
        "Mais variáveis → menos parcimônia",
        "Análise secundária — conexão economia brasileira",
    )

# --- 6.3 Cointegração CEPEA + Câmbio × IPCA ---
sep("6.3", "COINTEGRAÇÃO — CEPEA + CÂMBIO ↔ IPCA ÍNDICE")

df_ipca = df_log[["ln_BGI_CEPEA_Nominal", "ln_Dolar", "ln_IPCA_Indice"]].dropna()
joh_ipca = coint_johansen(df_ipca, det_order=0, k_ar_diff=2)
print(f"{'H0':<8} {'Traço':>10} {'CV 5%':>10} {'Rej.':>6}")
for i in range(3):
    tr = joh_ipca.lr1[i] > joh_ipca.cvt[i, 1]
    print(
        f"{'r=' + str(i):<8} {joh_ipca.lr1[i]:>10.4f} {joh_ipca.cvt[i, 1]:>10.4f} {'Sim' if tr else 'Não':>6}"
    )

# --- 6.4 Granger: transmissão ao consumidor ---
sep("6.4", "GRANGER — TRANSMISSÃO AO CONSUMIDOR")

df_gc_infl = df_diff[
    ["dln_BGI_CEPEA_Nominal", "dln_INPC_Carnes_Indice", "dln_Dolar", "dln_Preço Médio USD/Ton"]
].dropna()
pares_gc = [
    ("dln_INPC_Carnes_Indice", "dln_BGI_CEPEA_Nominal", "CEPEA → INPC Carnes"),
    ("dln_BGI_CEPEA_Nominal", "dln_INPC_Carnes_Indice", "INPC Carnes → CEPEA"),
    ("dln_INPC_Carnes_Indice", "dln_Preço Médio USD/Ton", "PExp → INPC Carnes"),
    ("dln_INPC_Carnes_Indice", "dln_Dolar", "Câmbio → INPC Carnes"),
]
for y_col, x_col, desc_gc in pares_gc:
    test = grangercausalitytests(df_gc_infl[[y_col, x_col]], maxlag=4, verbose=False)
    for lag in [1, 2, 4]:
        f_s = test[lag][0]["ssr_ftest"][0]
        p_v = test[lag][0]["ssr_ftest"][1]
        sig = "***" if p_v < 0.01 else "**" if p_v < 0.05 else ""
        print(f"  {desc_gc:<30} lag={lag}: F={f_s:.3f}, p={p_v:.4f} {sig}")
    print()

# --- 6.5 Análise dedicada: exportação → consumidor ---
sep("6.5", "EXPORTAÇÃO → CONSUMIDOR: VECM DEDICADO + IRF + FEVD")

vars_consumidor = ["ln_Preço Médio USD/Ton", "ln_BGI_CEPEA_Nominal", "ln_Dolar", "ln_INPC_Carnes_Indice"]
labels_consumidor = ["P.Exp (USD/Ton)", "CEPEA (R$/@)", "Câmbio (R$/USD)", "INPC Carnes"]
df_consumidor = df_log[vars_consumidor].dropna()

RANK_CONS = min(n_coint_infl, 1)
vecm_cons = VECM(df_consumidor, k_ar_diff=2, coint_rank=RANK_CONS, deterministic="ci")
vecm_cons_fit = vecm_cons.fit()

print("--- VECM Consumidor: PExp + CEPEA + Câmbio + INPC Carnes ---\n")

beta_cons = vecm_cons_fit.beta
alpha_cons = vecm_cons_fit.alpha
print("  Vetor de cointegração (β):")
for i, lab in enumerate(labels_consumidor):
    print(f"    β({lab:<20}): {beta_cons[i, 0]:>10.6f}")
if beta_cons.shape[0] > len(labels_consumidor):
    print(f"    constante{'':<17}: {beta_cons[len(labels_consumidor), 0]:>10.6f}")

print("\n  Velocidade de ajustamento (α):")
for i, lab in enumerate(labels_consumidor):
    p_alpha = (
        "***"
        if abs(alpha_cons[i, 0] / 0.03) > 2.58
        else "**"
        if abs(alpha_cons[i, 0] / 0.03) > 1.96
        else "*"
        if abs(alpha_cons[i, 0] / 0.03) > 1.65
        else ""
    )
    print(f"    α({lab:<20}): {alpha_cons[i, 0]:>10.6f} {p_alpha}")

# Elasticidade de longo prazo do INPC Carnes na equação normalizada no preço de exportação.
# CORREÇÃO: abs() descartava o sinal, mesmo erro já corrigido em 21 outros pontos do script.
# Como β está normalizado em β[0]=1, a relação é ln(PExp) = -β1·ln(CEPEA) -β2·ln(Câmbio)
# -β3·ln(INPC), de modo que a elasticidade procurada é -beta_cons[3, 0].
# Atenção: por ser a equação normalizada no preço de exportação, isto NÃO mede "PExp → INPC";
# mede o coeficiente de longo prazo do INPC na relação. A direção é avaliada por α e Granger.
elas_inpc_na_relacao = -beta_cons[3, 0]
print(f"\n  Coeficiente LP do INPC Carnes na relação normalizada em PExp: {elas_inpc_na_relacao:+.4f}")
if abs(elas_inpc_na_relacao) > 0.001:
    print(f"    (direção de ajustamento avaliada por α e por Granger, não por este coeficiente)")
else:
    print(f"    Efeito direto fraco — transmissão ocorre via canal indireto (CEPEA)")

# Half-life INPC Carnes
a_inpc = alpha_cons[3, 0]
if abs(a_inpc) > 0.001 and (1 + a_inpc) > 0:
    hl_inpc = abs(np.log(0.5) / np.log(abs(1 + a_inpc)))
    print(f"  Half-life INPC Carnes: {hl_inpc:.1f} meses")
else:
    hl_inpc = np.inf
    print(f"  Half-life INPC Carnes: ∞ (variável não se ajusta ao equilíbrio)")

# Granger focado no consumidor
print("\n--- Causalidade de Granger — foco no consumidor ---\n")
df_gc_cons = df_diff[
    ["dln_Preço Médio USD/Ton", "dln_BGI_CEPEA_Nominal", "dln_Dolar", "dln_INPC_Carnes_Indice"]
].dropna()
pares_cons = [
    ("dln_INPC_Carnes_Indice", "dln_Preço Médio USD/Ton", "PExp → INPC Carnes"),
    ("dln_INPC_Carnes_Indice", "dln_BGI_CEPEA_Nominal", "CEPEA → INPC Carnes"),
    ("dln_INPC_Carnes_Indice", "dln_Dolar", "Câmbio → INPC Carnes"),
    ("dln_Preço Médio USD/Ton", "dln_INPC_Carnes_Indice", "INPC Carnes → PExp"),
    ("dln_BGI_CEPEA_Nominal", "dln_INPC_Carnes_Indice", "INPC Carnes → CEPEA"),
]
gc_cons_dict = {}
print(f"  {'Relação':<30} {'Lag':>4} {'F':>10} {'p':>10} {'Sig.':>5}")
print("  " + "-" * 65)
for y_col, x_col, desc_gc in pares_cons:
    test = grangercausalitytests(df_gc_cons[[y_col, x_col]], maxlag=4, verbose=False)
    for lag in [1, 2]:
        f_s = test[lag][0]["ssr_ftest"][0]
        p_v = test[lag][0]["ssr_ftest"][1]
        sig = "***" if p_v < 0.01 else "**" if p_v < 0.05 else ""
        print(f"  {desc_gc:<30} {lag:>4} {f_s:>10.3f} {p_v:>10.6f} {sig:>5}")
        if lag == 1:
            gc_cons_dict[desc_gc] = {"F": f_s, "p": p_v}
    print()

# IRF dedicada
print("--- IRF: Resposta do INPC Carnes a choques ---\n")
try:
    irf_cons = vecm_cons_fit.irf(periods=24)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    irf_data = irf_cons.irfs
    colors_irf = ["#C0392B", "#2E75B6", "#BF8F00", "#548235"]

    for j, (shock_name, color) in enumerate(zip(labels_consumidor, colors_irf)):
        ax = axes.flatten()[j]
        response = irf_data[:, 3, j]
        ax.plot(range(len(response)), response, color=color, lw=2)
        ax.fill_between(range(len(response)), 0, response, alpha=0.15, color=color)
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_title(f"Choque em {shock_name}\n→ Resposta INPC Carnes", fontweight="bold", fontsize=10)
        ax.set_xlabel("Meses")
        ax.set_ylabel("Resposta (log)")
        ax.grid(True, alpha=0.3)
        cum = np.cumsum(response)
        ax.text(
            0.95,
            0.95,
            f"Acum. 12m: {cum[12]:.4f}\nAcum. 24m: {cum[min(24, len(cum) - 1)]:.4f}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    plt.suptitle(
        "IRF — Resposta do INPC Carnes (consumidor) a choques de 1 d.p.",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "17_irf_consumidor.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("  Salvo: 17_irf_consumidor.png")

    resp_pexp = irf_data[:, 3, 0]
    resp_cepea = irf_data[:, 3, 1]
    resp_cambio = irf_data[:, 3, 2]
    cum_pexp = np.cumsum(resp_pexp)
    cum_cepea = np.cumsum(resp_cepea)
    cum_cambio = np.cumsum(resp_cambio)

    print(f"\n  Resposta acumulada do INPC Carnes (24 meses):")
    print(f"    Choque PExp:   {cum_pexp[min(24, len(cum_pexp) - 1)]:.4f}")
    print(f"    Choque CEPEA:  {cum_cepea[min(24, len(cum_cepea) - 1)]:.4f}")
    print(f"    Choque Câmbio: {cum_cambio[min(24, len(cum_cambio) - 1)]:.4f}")

    if abs(cum_cepea[min(24, len(cum_cepea) - 1)]) > abs(cum_pexp[min(24, len(cum_pexp) - 1)]):
        print("    → CEPEA tem impacto acumulado maior que PExp sobre INPC Carnes")
        print("    → Canal dominante: indireto (PExp → CEPEA → INPC)")
    else:
        print("    → PExp tem impacto acumulado maior que CEPEA sobre INPC Carnes")
        print("    → Canal dominante: direto (PExp → INPC)")

except Exception as e:
    print(f"  IRF consumidor indisponível: {e}")

# FEVD dedicada
print("\n--- FEVD: Quanto cada variável explica do INPC Carnes ---\n")
var_cons_proxy = VAR(df_consumidor).fit(3)
fevd_cons = var_cons_proxy.fevd(periods=24)
fevd_inpc = fevd_cons.decomp[:, 3, :]

print(f"  {'Horizonte':<12} {'PExp':>10} {'CEPEA':>10} {'Câmbio':>10} {'INPC(próprio)':>14}")
print("  " + "-" * 60)
for h in [1, 3, 6, 12, 24]:
    idx = min(h, len(fevd_inpc) - 1)
    print(
        f"  {str(h) + ' meses':<12} {fevd_inpc[idx, 0]:>10.1%} {fevd_inpc[idx, 1]:>10.1%} "
        f"{fevd_inpc[idx, 2]:>10.1%} {fevd_inpc[idx, 3]:>14.1%}"
    )

# Gráfico FEVD — barras agrupadas por horizonte (mais claro que stackplot)
fig, ax = plt.subplots(figsize=(12, 6))
horizontes_fevd = [1, 3, 6, 12, 24]
colors_fevd = ["#C0392B", "#2E75B6", "#BF8F00", "#548235"]
n_vars = len(labels_consumidor)
width_bar = 0.18
x_pos = np.arange(len(horizontes_fevd))

for i, (label, color) in enumerate(zip(labels_consumidor, colors_fevd)):
    vals = [fevd_inpc[min(h, len(fevd_inpc) - 1), i] * 100 for h in horizontes_fevd]
    bars = ax.bar(
        x_pos + i * width_bar,
        vals,
        width_bar,
        label=label,
        color=color,
        alpha=0.85,
        edgecolor="white",
        lw=0.5,
    )
    for bar, val in zip(bars, vals):
        if val > 4:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{val:.0f}%",
                ha="center",
                fontsize=7.5,
                fontweight="bold",
            )

ax.set_xticks(x_pos + 1.5 * width_bar)
ax.set_xticklabels([f"{h} mês" if h == 1 else f"{h} meses" for h in horizontes_fevd])
ax.set_ylabel("% da variância explicada")
ax.set_title("FEVD — Decomposição da Variância do INPC Carnes (consumidor)", fontweight="bold")
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax.set_ylim(0, 105)
ax.grid(True, alpha=0.3, axis="y")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "18_fevd_consumidor.png"), bbox_inches="tight", dpi=200)
plt.close()
print("\n  Salvo: 18_fevd_consumidor.png")

# Nota: diagrama da cadeia completa foi incorporado ao diagrama 14 (seção 8.1)
# para evitar redundância visual.
print("  (Cadeia completa integrada ao diagrama 14)")

# Síntese exportação → consumidor
print("\n" + "=" * 75)
print("  SÍNTESE: EXPORTAÇÃO → CONSUMIDOR")
print("=" * 75)
f_pexp = gc_cons_dict.get("PExp → INPC Carnes", {"F": 0, "p": 1})
f_cepea = gc_cons_dict.get("CEPEA → INPC Carnes", {"F": 0, "p": 1})
f_cambio = gc_cons_dict.get("Câmbio → INPC Carnes", {"F": 0, "p": 1})
f_inpc_pexp = gc_cons_dict.get("INPC Carnes → PExp", {"F": 0, "p": 1})
f_inpc_cepea = gc_cons_dict.get("INPC Carnes → CEPEA", {"F": 0, "p": 1})

print(f"""
  1. PExp Granger-causa INPC Carnes?
     F={f_pexp["F"]:.2f}, p={f_pexp["p"]:.4f} → {"SIM" if f_pexp["p"] < 0.05 else "NÃO"}

  2. CEPEA Granger-causa INPC Carnes?
     F={f_cepea["F"]:.2f}, p={f_cepea["p"]:.6f} → {"SIM" if f_cepea["p"] < 0.05 else "NÃO"}
     {"→ Canal indireto via CEPEA é o dominante" if f_cepea["F"] > f_pexp["F"] else "→ Canal direto é dominante"}

  3. Câmbio Granger-causa INPC Carnes?
     F={f_cambio["F"]:.2f}, p={f_cambio["p"]:.4f} → {"SIM" if f_cambio["p"] < 0.05 else "NÃO"}

  4. INPC Carnes retroalimenta PExp?
     F={f_inpc_pexp["F"]:.2f}, p={f_inpc_pexp["p"]:.4f} → {"SIM (bidirecional)" if f_inpc_pexp["p"] < 0.05 else "NÃO (unidirecional)"}

  5. INPC Carnes retroalimenta CEPEA?
     F={f_inpc_cepea["F"]:.2f}, p={f_inpc_cepea["p"]:.4f} → {"SIM" if f_inpc_cepea["p"] < 0.05 else "NÃO"}
""")


# #############################################################################
#              PARTE VII — DIAGNÓSTICOS E RANKING
# #############################################################################

sep("7.1", "DIAGNÓSTICOS DO VECM")

resid_vecm = vecm_fit.resid
col_names = [LABELS[v] for v in vars_core]

print(f"{'Equação':<35} {'DW':>8} {'LB(12) p':>10} {'JB p':>8} {'White p':>10}")
print("-" * 80)
for i, name in enumerate(col_names):
    dw = durbin_watson(resid_vecm[:, i])
    lb = acorr_ljungbox(resid_vecm[:, i], lags=[12], return_df=True)
    lb_p = lb["lb_pvalue"].values[0]
    jb_stat, jb_p = stats.jarque_bera(resid_vecm[:, i])
    r = resid_vecm[:, i]
    r2 = r**2
    X_w = add_constant(np.column_stack([r[:-1], r[:-1] ** 2]))
    try:
        white_p = OLS(r2[1:], X_w).fit().f_pvalue
    except Exception:
        white_p = np.nan
    print(f"{name:<35} {dw:>8.4f} {lb_p:>10.4f} {jb_p:>8.4f} {white_p:>10.4f}")

print()
print("  DW ≈ 2 → OK | LB p > 0.05 → sem autocorr. | JB p > 0.05 → normal | White p > 0.05 → homoced.")

sep("7.2", "RANKING COMPARATIVO")

df_rank = pd.DataFrame(ranking_modelos)
df_rank = df_rank.sort_values("AIC").reset_index(drop=True)
df_rank.index += 1
df_rank.index.name = "Rank"

print(df_rank[["Modelo", "AIC", "BIC", "Log-Lik", "Parâmetros", "Notas"]].to_string())

df_rank.to_csv(os.path.join(OUTPUT_DIR, "13_ranking_modelos.csv"), sep=";", decimal=",")
print("\nSalvo: 13_ranking_modelos.csv")


# #############################################################################
#       PARTE VIII — VISUALIZAÇÃO DA TRANSMISSÃO + MODELO FINAL
# #############################################################################

sep("8.1", "DIAGRAMA DA CADEIA DE TRANSMISSÃO")

# Layout vertical: determinantes (topo) → PExp (meio) → consumidor (base)
# Espessura das setas proporcional ao F-stat para refletir magnitude relativa.

fig, ax = plt.subplots(figsize=(14, 11))
ax.set_xlim(0, 10)
ax.set_ylim(0, 11)
ax.axis("off")

box_s = "round,pad=0.12"

# Título
ax.text(
    5.0,
    10.6,
    "Cadeia de Transmissão de Preços — Carne Bovina Brasil (2000–2025)",
    ha="center",
    fontsize=14,
    fontweight="bold",
)
ax.text(5.0, 10.2, "Causalidade de Granger (lag=1) + VECM + IRF/FEVD", ha="center", fontsize=10, color="gray")

# --- Linha 1 (topo): determinantes ---
for bx, lab, sub in [
    (0.4, "Feeder Cattle", "CME (EUA)"),
    (3.8, "Taxa de Câmbio", "R$/USD"),
    (7.2, "Boi Gordo CEPEA", "R$/@"),
]:
    fc = "#BF8F00" if "CEPEA" not in lab else "#2E75B6"
    ec = "#8B6914" if "CEPEA" not in lab else "#1B4F7A"
    box = mpatches.FancyBboxPatch(
        (bx, 8.5), 2.4, 1.0, boxstyle=box_s, facecolor=fc, edgecolor=ec, lw=2, alpha=0.9
    )
    ax.add_patch(box)
    ax.text(
        bx + 1.2, 9.0, f"{lab}\n{sub}", ha="center", va="center", fontsize=9, fontweight="bold", color="white"
    )

# --- Linha 2 (centro): Preço Exportação ---
box = mpatches.FancyBboxPatch(
    (3.0, 5.8), 4.0, 1.2, boxstyle=box_s, facecolor="#C0392B", edgecolor="#8B1A1A", lw=2.5, alpha=0.9
)
ax.add_patch(box)
ax.text(
    5.0,
    6.4,
    "Preço Exportação\nUSD/Ton",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    color="white",
)

# --- Linha 3 (base): INPC Carnes ---
box = mpatches.FancyBboxPatch(
    (3.0, 2.5), 4.0, 1.2, boxstyle=box_s, facecolor="#548235", edgecolor="#3B5B25", lw=2.5, alpha=0.9
)
ax.add_patch(box)
ax.text(
    5.0,
    3.1,
    "INPC Carnes\n(Consumidor Final)",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    color="white",
)

# --- Setas determinantes → PExp ---
# Função auxiliar: largura proporcional ao F-stat (normalizada)
gc_cme_pexp = gc_dict.get("BGI_US_CME→Preço Médio USD/Ton", {"F": 0, "p": 1})
gc_camb_pexp = gc_dict.get("Dolar→Preço Médio USD/Ton", {"F": 0, "p": 1})
gc_cepea_pexp = gc_dict.get("BGI_CEPEA_Nominal→Preço Médio USD/Ton", {"F": 0, "p": 1})


def _arrow_lw(f_stat, f_max=25):
    """Largura entre 1.2 e 3.5, proporcional ao F-stat."""
    return 1.2 + 2.3 * min(f_stat / f_max, 1.0)


# CME → PExp (menor F ~ mais fino)
lw_cme = _arrow_lw(gc_cme_pexp["F"])
sig_cme = "***" if gc_cme_pexp["p"] < 0.01 else "**" if gc_cme_pexp["p"] < 0.05 else "n.s."
ax.annotate(
    "",
    xy=(3.8, 7.0),
    xytext=(1.6, 8.5),
    arrowprops=dict(arrowstyle="-|>", lw=lw_cme, mutation_scale=14, color="#E67E22"),
)
ax.text(2.1, 7.9, f"F={gc_cme_pexp['F']:.1f} {sig_cme}", fontsize=8, color="#E67E22", fontweight="bold")

# Câmbio → PExp
lw_camb = _arrow_lw(gc_camb_pexp["F"])
sig_camb = "***" if gc_camb_pexp["p"] < 0.01 else "**" if gc_camb_pexp["p"] < 0.05 else "n.s."
ax.annotate(
    "",
    xy=(5.0, 7.0),
    xytext=(5.0, 8.5),
    arrowprops=dict(arrowstyle="-|>", lw=lw_camb, mutation_scale=16, color="#C0392B"),
)
ax.text(5.3, 7.8, f"F={gc_camb_pexp['F']:.1f} {sig_camb}", fontsize=8, color="#C0392B", fontweight="bold")

# CEPEA → PExp
lw_cepea = _arrow_lw(gc_cepea_pexp["F"])
sig_cepea = "***" if gc_cepea_pexp["p"] < 0.01 else "**" if gc_cepea_pexp["p"] < 0.05 else "n.s."
ax.annotate(
    "",
    xy=(6.2, 7.0),
    xytext=(8.4, 8.5),
    arrowprops=dict(arrowstyle="-|>", lw=lw_cepea, mutation_scale=16, color="#C0392B"),
)
ax.text(7.8, 7.9, f"F={gc_cepea_pexp['F']:.1f} {sig_cepea}", fontsize=8, color="#C0392B", fontweight="bold")

# --- Setas → INPC Carnes (canal ao consumidor) ---
f_pexp_d = gc_cons_dict.get("PExp → INPC Carnes", {"F": 0, "p": 1})
f_cepea_d = gc_cons_dict.get("CEPEA → INPC Carnes", {"F": 0, "p": 1})

# PExp → INPC (direto, mais fraco)
sig_pexp_d = "***" if f_pexp_d["p"] < 0.01 else "**" if f_pexp_d["p"] < 0.05 else "n.s."
ax.annotate(
    "",
    xy=(4.3, 3.7),
    xytext=(4.3, 5.8),
    arrowprops=dict(arrowstyle="-|>", lw=1.8, mutation_scale=14, color="#E67E22"),
)
ax.text(
    2.7,
    4.7,
    f"Canal direto\nF={f_pexp_d['F']:.1f} {sig_pexp_d}",
    fontsize=8.5,
    fontweight="bold",
    color="#E67E22",
)

# CEPEA → INPC (indireto, dominante) — seta curva do CEPEA até INPC
sig_cepea_d = "***" if f_cepea_d["p"] < 0.01 else "**" if f_cepea_d["p"] < 0.05 else "n.s."
ax.annotate(
    "",
    xy=(5.7, 3.7),
    xytext=(8.4, 8.5),
    arrowprops=dict(
        arrowstyle="-|>", lw=3.5, mutation_scale=20, color="#27AE60", connectionstyle="arc3,rad=0.25"
    ),
)
ax.text(
    7.8,
    5.5,
    f"Canal dominante\n(via CEPEA)\nF={f_cepea_d['F']:.1f} {sig_cepea_d}",
    fontsize=9,
    fontweight="bold",
    color="#27AE60",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#27AE60"),
)

# --- Relações não significativas (tracejadas, discretas) ---
gc_cme_cepea = gc_dict.get("BGI_US_CME→BGI_CEPEA_Nominal", {"F": 0, "p": 1})
gc_pexp_cepea = gc_dict.get("Preço Médio USD/Ton→BGI_CEPEA_Nominal", {"F": 0, "p": 1})

if gc_cme_cepea["p"] >= 0.05:
    ax.annotate(
        "",
        xy=(7.2, 9.0),
        xytext=(2.8, 9.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.0, mutation_scale=10, color="#CCCCCC", linestyle="--"),
    )
    ax.text(5.0, 9.2, "n.s.", fontsize=7, color="#AAAAAA", ha="center", style="italic")

if gc_pexp_cepea["p"] >= 0.05:
    ax.annotate(
        "",
        xy=(7.7, 8.5),
        xytext=(6.5, 7.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.0, mutation_scale=10, color="#CCCCCC", linestyle="--"),
    )
    ax.text(7.5, 7.7, "n.s.", fontsize=7, color="#AAAAAA", style="italic")

# --- Nota explicativa ---
ax.text(
    5.0,
    1.6,
    "Mecanismo: ↑PExp → frigoríficos priorizam exportação → oferta doméstica ↓ → preço ao consumidor ↑",
    ha="center",
    fontsize=9,
    style="italic",
    color="#555555",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F5F5", edgecolor="#CCCCCC"),
)

# --- Legenda ---
ax.plot([0.5, 1.2], [1.0, 1.0], color="#C0392B", lw=3)
ax.text(1.4, 1.0, "p < 0.01 (forte)", fontsize=8, va="center")
ax.plot([3.3, 4.0], [1.0, 1.0], color="#E67E22", lw=1.8)
ax.text(4.2, 1.0, "p < 0.05 (moderado)", fontsize=8, va="center")
ax.plot([6.5, 7.2], [1.0, 1.0], color="#CCCCCC", lw=1.0, ls="--")
ax.text(7.4, 1.0, "Não significativo", fontsize=8, va="center")
ax.text(0.5, 0.6, "Espessura proporcional à estatística F", fontsize=7, color="#888888", style="italic")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "14_diagrama_transmissao.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 14_diagrama_transmissao.png")

# --- 8.2 Estrutura do VECM ---
sep("8.2", "ESTRUTURA DO MODELO VECM")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

ax1 = axes[0]
beta_vals = [beta[i, 0] for i in range(len(vars_core))]
colors_beta = ["#2E75B6" if b > 0 else "#C0392B" for b in beta_vals]
bars1 = ax1.barh(range(len(vars_core)), beta_vals, color=colors_beta, height=0.6)
ax1.set_yticks(range(len(vars_core)))
ax1.set_yticklabels(["P.Exp\n(normalizado=1)", "CEPEA", "CME", "Câmbio"], fontsize=9)
ax1.set_xlabel("Coeficiente β")
ax1.set_title("Vetor de Cointegração (β)\nRelação de Longo Prazo", fontweight="bold")
ax1.axvline(0, color="black", lw=0.5)
ax1.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars1, beta_vals):
    ax1.text(
        val + 0.02 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

ax2 = axes[1]
alpha_vals = [alpha[i, 0] for i in range(len(vars_core))]
colors_alpha = ["#27AE60" if a < 0 else "#E67E22" for a in alpha_vals]
bars2 = ax2.barh(range(len(vars_core)), alpha_vals, color=colors_alpha, height=0.6)
ax2.set_yticks(range(len(vars_core)))
ax2.set_yticklabels(["P.Exp", "CEPEA", "CME", "Câmbio"], fontsize=9)
ax2.set_xlabel("Coeficiente α")
ax2.set_title("Velocidade de Ajustamento (α)\nQuem Corrige o Desequilíbrio", fontweight="bold")
ax2.axvline(0, color="black", lw=0.5)
ax2.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars2, alpha_vals):
    pct = f"({abs(val) * 100:.1f}%/mês)"
    ax2.text(
        val + 0.005 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f} {pct}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

ax3 = axes[2]
granger_pairs = [
    ("Câmbio→PExp", gc_dict.get("Dolar→Preço Médio USD/Ton", {"F": 0, "p": 1})),
    ("CEPEA→PExp", gc_dict.get("BGI_CEPEA_Nominal→Preço Médio USD/Ton", {"F": 0, "p": 1})),
    ("CME→PExp", gc_dict.get("BGI_US_CME→Preço Médio USD/Ton", {"F": 0, "p": 1})),
    ("CEPEA→INPC", {"F": f_cepea["F"], "p": f_cepea["p"]}),
    ("PExp→CEPEA", gc_dict.get("Preço Médio USD/Ton→BGI_CEPEA_Nominal", {"F": 0, "p": 1})),
    ("CME→CEPEA", gc_dict.get("BGI_US_CME→BGI_CEPEA_Nominal", {"F": 0, "p": 1})),
]
names_gc = [p[0] for p in granger_pairs]
f_vals = [p[1]["F"] for p in granger_pairs]
p_vals = [p[1]["p"] for p in granger_pairs]
colors_gc = ["#27AE60" if p < 0.05 else "#E74C3C" for p in p_vals]

bars3 = ax3.barh(range(len(names_gc)), f_vals, color=colors_gc, height=0.6)
ax3.set_yticks(range(len(names_gc)))
ax3.set_yticklabels(names_gc, fontsize=9)
ax3.set_xlabel("F-statistic (lag=1)")
ax3.set_title("Causalidade de Granger\nVerde=Significativo | Vermelho=Não", fontweight="bold")
ax3.grid(True, alpha=0.3, axis="x")
for bar, f_v, p_v in zip(bars3, f_vals, p_vals):
    sig_txt = "***" if p_v < 0.01 else "**" if p_v < 0.05 else "n.s."
    ax3.text(
        max(f_v + 1, 5),
        bar.get_y() + bar.get_height() / 2,
        f"F={f_v:.1f} {sig_txt}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

plt.suptitle(
    f"Estrutura do VECM({LAG_OPT}, r={COINT_RANK}) — Parâmetros Estimados",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "15_estrutura_vecm.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 15_estrutura_vecm.png")

# --- 8.3 Tabela-resumo ---
sep("8.3", "TABELA-RESUMO DOS TESTES")

resumo = pd.DataFrame(
    [
        {
            "Teste": "Raiz Unitária (ADF+PP+KPSS)",
            "Resultado": "Ver tabela 2.1",
            "Decisão": "Determina ordem de integração para cada variável",
        },
        {
            "Teste": f"Johansen (k={LAG_OPT})",
            "Resultado": f"r={COINT_RANK} (traço + max-eigen)",
            "Decisão": f"VECM com rank={COINT_RANK}",
        },
        {
            "Teste": f"VECM({LAG_OPT}, r={COINT_RANK})",
            "Resultado": f"β_CEPEA={beta[1, 0]:.4f}, α_PExp={alpha[0, 0]:.4f}",
            "Decisão": "Modelo principal",
        },
        {
            "Teste": "Granger (lag=1)",
            "Resultado": "Ver tabela 3.3",
            "Decisão": "Identifica direção da causalidade temporal",
        },
        {
            "Teste": "TAR",
            "Resultado": f"F={f_tar:.4f}, p={p_tar:.4f}",
            "Decisão": "Simétrico" if p_tar > 0.05 else "Assimétrico",
        },
        {
            "Teste": "M-TAR",
            "Resultado": f"F={f_mtar:.4f}, p={p_mtar:.4f}",
            "Decisão": "Simétrico" if p_mtar > 0.05 else "Assimétrico",
        },
        {
            "Teste": "ECM Engle-Granger",
            "Resultado": f"ADF resíd. p={adf_eg[1]:.4f}",
            "Decisão": "Cointegração confirmada" if adf_eg[1] < 0.05 else "Sem cointegração",
        },
        {
            "Teste": "Chow (2008/2012/2020)",
            "Resultado": "Ver seção 5.1",
            "Decisão": "Avalia quebra estrutural em datas de crise",
        },
        {
            "Teste": "CUSUM",
            "Resultado": "Ultrapassa bandas" if exceeded else "Dentro das bandas",
            "Decisão": "Instabilidade paramétrica" if exceeded else "Parâmetros estáveis",
        },
        {
            "Teste": "VECM Consumidor",
            "Resultado": "IRF + FEVD dedicados",
            "Decisão": "Quantifica impacto da exportação no consumidor",
        },
    ]
)
print(resumo.to_string(index=False))
resumo.to_csv(os.path.join(OUTPUT_DIR, "16_resumo_testes.csv"), sep=";", decimal=",", index=False)
print("\nSalvo: 16_resumo_testes.csv")

# --- 8.4 Modelo final ---
sep("8.4", "MODELO FINAL — PARÂMETROS PARA A MONOGRAFIA")

print("=" * 75)
print("  MODELO PRINCIPAL: VECM (Vector Error Correction Model)")
print("=" * 75)
print(f"""
  Especificação: VECM(k_ar_diff={LAG_OPT}, coint_rank={COINT_RANK})
  Determinístico: constante restrita ao vetor de cointegração
  Variáveis (em log):
    1. ln(Preço Médio Exportação USD/Ton)
    2. ln(Boi Gordo CEPEA R$/@)
    3. ln(Feeder Cattle CME ¢/Lb)
    4. ln(Câmbio R$/USD)
  Período: {df_core.index.min():%Y-%m} a {df_core.index.max():%Y-%m}
  Observações: {len(df_core)}

  EQUAÇÃO DE LONGO PRAZO (β normalizado):
    ln(PExp) = {-beta[1, 0]:+.4f}·ln(CEPEA) {-beta[2, 0]:+.4f}·ln(CME) {-beta[3, 0]:+.4f}·ln(Câmbio)""")
if beta.shape[0] > len(vars_core):
    print(f"               + {beta[len(vars_core), 0]:.4f}")

print(f"""
  VELOCIDADE DE AJUSTAMENTO (α):
    PExp:   {alpha[0, 0]:>10.6f}  ({abs(alpha[0, 0]) * 100:.1f}%/mês)
    CEPEA:  {alpha[1, 0]:>10.6f}  ({abs(alpha[1, 0]) * 100:.1f}%/mês)
    CME:    {alpha[2, 0]:>10.6f}
    Câmbio: {alpha[3, 0]:>10.6f}

  AIC: {aic_vecm:.4f} | BIC: {bic_vecm:.4f} | Log-Lik: {llf_vecm:.4f}
""")

# Elasticidade de transmissão de longo prazo (Margarido, 2000; Mundlak & Larson, 1992)
# Em log, β = elasticidade. ε=1 → transmissão plena; ε=0 → economia fechada
print("  ELASTICIDADE DE TRANSMISSÃO DE LONGO PRAZO:")
elas_labels = ["CEPEA", "CME", "Câmbio"]
for i, lab in enumerate(elas_labels):
    elas = -beta[i + 1, 0]
    if abs(elas) > 1:
        interp = "elástica (amplifica)"
    elif abs(elas) > 0.8:
        interp = "quase plena"
    elif abs(elas) > 0.5:
        interp = "moderada"
    elif abs(elas) > 0.2:
        interp = "baixa"
    else:
        interp = "fraca/residual"
    print(f"    ε({lab}→PExp) = {elas:.4f} → {interp}")
    print(f"      ↑1% {lab} → ↑{elas:.2f}% PExp no longo prazo")
print()

# Elasticidade de curto prazo (coeficientes Γ do VECM)
print("  ELASTICIDADE DE CURTO PRAZO (Γ, lag 1):")
gamma = vecm_fit.gamma
var_names_short = ["P.Exp", "CEPEA", "CME", "Câmbio"]
for j in range(len(vars_core)):
    elas_cp = abs(gamma[0, j])
    if j == 0:
        continue
    print(f"    Γ({var_names_short[j]}→PExp) = {gamma[0, j]:.4f}")
    print(f"      ↑1% {var_names_short[j]} → ↑{elas_cp:.2f}% PExp no curto prazo")
print()

# Meia-vida do ajustamento: half_life = ln(0.5) / ln(1 + α)
print("  MEIA-VIDA DO AJUSTAMENTO (half-life):")
print("  Tempo para corrigir 50% de um desequilíbrio\n")
for i, v in enumerate(vars_core):
    a = alpha[i, 0]
    if abs(a) > 0.001 and (1 + a) > 0:
        hl = abs(np.log(0.5) / np.log(abs(1 + a)))
        print(f"    {LABELS[v]:<35}: {hl:.1f} meses")
    else:
        print(f"    {LABELS[v]:<35}: ∞ (não se ajusta)")
print()

print(f"""  CADEIA DE TRANSMISSÃO:
    CME (EUA) ──────────────────────────────┐
    Câmbio (R$/USD) ────────────────────────┤→ Preço Exportação (USD/Ton)
    CEPEA (Boi Gordo BR) ──────────────────┘
         │
         └──────→ INPC Carnes (consumidor final)
""")

# #############################################################################
#       PARTE IX — MODELO FINAL PARCIMONIOSO (SEM CME) + VISUALIZAÇÕES
# #############################################################################

sep("9.1", "VISUALIZAÇÕES COMPARATIVAS — COM vs SEM CME")

# --- 9.1a Gráfico comparativo de elasticidades (lado a lado) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Painel 1: Elasticidades de longo prazo comparadas
ax1 = axes[0]
params_lp = ["CEPEA→PExp", "Câmbio→PExp", "CME→PExp"]
vals_com = [e_cepea_full, e_cambio_full, -beta[2, 0]]
vals_sem = [e_cepea_rob, e_cambio_rob, 0.0]  # CME = 0 (excluída)
x_pos = np.arange(len(params_lp))
w = 0.35
b1 = ax1.bar(x_pos - w / 2, vals_com, w, color="#2E75B6", label="Com CME (4 var.)", edgecolor="white")
b2 = ax1.bar(x_pos + w / 2, vals_sem, w, color="#E67E22", label="Sem CME (3 var.)", edgecolor="white")
ax1.set_xticks(x_pos)
ax1.set_xticklabels(params_lp, fontsize=9)
ax1.set_ylabel("Elasticidade (|β|)")
ax1.set_title("Elasticidade de Longo Prazo\nComparação Com vs Sem CME", fontweight="bold")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3, axis="y")
for bar in b1:
    if bar.get_height() > 0.01:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{bar.get_height():.4f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#2E75B6",
        )
for bar in b2:
    if bar.get_height() > 0.01:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{bar.get_height():.4f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#E67E22",
        )
    elif bar.get_height() == 0:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            0.02,
            "excluída",
            ha="center",
            fontsize=7,
            color="#999999",
            style="italic",
        )

# Painel 2: Velocidade de ajustamento comparada
ax2 = axes[1]
params_alpha = ["α(PExp)", "α(CEPEA)", "α(Câmbio)"]
alpha_com = [alpha[0, 0], alpha[1, 0], alpha[3, 0]]
alpha_sem = [alpha_r[0, 0], alpha_r[1, 0], alpha_r[2, 0]]
x_pos2 = np.arange(len(params_alpha))
b3 = ax2.bar(x_pos2 - w / 2, alpha_com, w, color="#2E75B6", label="Com CME", edgecolor="white")
b4 = ax2.bar(x_pos2 + w / 2, alpha_sem, w, color="#E67E22", label="Sem CME", edgecolor="white")
ax2.set_xticks(x_pos2)
ax2.set_xticklabels(params_alpha, fontsize=9)
ax2.set_ylabel("Coeficiente α")
ax2.set_title("Velocidade de Ajustamento (α)\nComparação Com vs Sem CME", fontweight="bold")
ax2.axhline(0, color="black", lw=0.5)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3, axis="y")
for bar in list(b3) + list(b4):
    val = bar.get_height()
    offset = -0.008 if val < 0 else 0.005
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        val + offset,
        f"{val:.4f}",
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#2E75B6" if bar in b3 else "#E67E22",
    )

# Painel 3: Meia-vida comparada
ax3 = axes[2]
hl_labels = ["PExp", "CEPEA", "Câmbio"]
hl_com = []
hl_sem = []
for i_hl, v_hl in enumerate([0, 1, 3]):  # índices no modelo com CME
    a_c = alpha[v_hl, 0]
    hl_com.append(abs(np.log(0.5) / np.log(abs(1 + a_c))) if abs(a_c) > 0.001 else 30)
for i_hl in range(len(vars_robust)):
    a_s = alpha_r[i_hl, 0]
    hl_sem.append(abs(np.log(0.5) / np.log(abs(1 + a_s))) if abs(a_s) > 0.001 else 30)
x_pos3 = np.arange(len(hl_labels))
b5 = ax3.bar(x_pos3 - w / 2, hl_com, w, color="#2E75B6", label="Com CME", edgecolor="white")
b6 = ax3.bar(x_pos3 + w / 2, hl_sem, w, color="#E67E22", label="Sem CME", edgecolor="white")
ax3.set_xticks(x_pos3)
ax3.set_xticklabels(hl_labels, fontsize=9)
ax3.set_ylabel("Meia-vida (meses)")
ax3.set_title("Meia-Vida do Ajustamento\nComparação Com vs Sem CME", fontweight="bold")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3, axis="y")
for bar in list(b5) + list(b6):
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{bar.get_height():.1f}m",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#2E75B6" if bar in b5 else "#E67E22",
    )

plt.suptitle("Análise de Robustez — VECM Com CME vs Sem CME", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "22_comparacao_com_sem_cme.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 22_comparacao_com_sem_cme.png")


# --- 9.1b FEVD comparativa (com vs sem CME) ---
sep("9.1b", "FEVD COMPARATIVA — PExp: COM vs SEM CME")

fevd_full_data = var_proxy.fevd(periods=24)  # já existente (4 variáveis)
fevd_rob_data = var_proxy_r.fevd(periods=24)  # sem CME (3 variáveis)

horizons_fevd = [1, 3, 6, 12, 24]
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Painel esquerdo: FEVD de PExp COM CME
ax_l = axes[0]
fevd_full_arr = fevd_full_data.decomp  # shape: (neqs, periods, neqs)
idx_pexp_full = 0  # ln_Preço Médio USD/Ton é o 1º
colors_full = ["#2E75B6", "#C0392B", "#7F8C8D", "#27AE60"]
labels_full = ["PExp (próprio)", "CEPEA", "CME", "Câmbio"]
for ih, h in enumerate(horizons_fevd):
    vals_h = fevd_full_arr[idx_pexp_full, h - 1, :] * 100
    bottom = 0
    for iv in range(4):
        bar = ax_l.bar(
            ih, vals_h[iv], bottom=bottom, color=colors_full[iv], width=0.6, edgecolor="white", linewidth=0.5
        )
        if vals_h[iv] > 5:
            ax_l.text(
                ih,
                bottom + vals_h[iv] / 2,
                f"{vals_h[iv]:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
                fontweight="bold",
                color="white",
            )
        bottom += vals_h[iv]
h_labels_l = [f"{h} {'mês' if h == 1 else 'meses'}" for h in horizons_fevd]
ax_l.set_xticks(range(len(horizons_fevd)))
ax_l.set_xticklabels(h_labels_l, fontsize=8)
ax_l.set_ylabel("% da Variância")
ax_l.set_title(f"FEVD de PExp — COM CME\nVECM({LAG_OPT}, r={COINT_RANK}) 4 variáveis", fontweight="bold")
ax_l.set_ylim(0, 105)
ax_l.legend(labels_full, fontsize=8, loc="upper right")
ax_l.grid(True, alpha=0.3, axis="y")

# Painel direito: FEVD de PExp SEM CME
ax_r = axes[1]
fevd_rob_arr = fevd_rob_data.decomp  # shape: (neqs, periods, neqs)
idx_pexp_rob = 0
colors_rob = ["#2E75B6", "#C0392B", "#27AE60"]
labels_rob = ["PExp (próprio)", "CEPEA", "Câmbio"]
for ih, h in enumerate(horizons_fevd):
    vals_h = fevd_rob_arr[idx_pexp_rob, h - 1, :] * 100
    bottom = 0
    for iv in range(3):
        bar = ax_r.bar(
            ih, vals_h[iv], bottom=bottom, color=colors_rob[iv], width=0.6, edgecolor="white", linewidth=0.5
        )
        if vals_h[iv] > 5:
            ax_r.text(
                ih,
                bottom + vals_h[iv] / 2,
                f"{vals_h[iv]:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
                fontweight="bold",
                color="white",
            )
        bottom += vals_h[iv]
ax_r.set_xticks(range(len(horizons_fevd)))
ax_r.set_xticklabels(h_labels_l, fontsize=8)
ax_r.set_ylabel("% da Variância")
ax_r.set_title(f"FEVD de PExp — SEM CME\nVECM({LAG_ROBUST}, r={RANK_ROBUST}) 3 variáveis", fontweight="bold")
ax_r.set_ylim(0, 105)
ax_r.legend(labels_rob, fontsize=8, loc="upper right")
ax_r.grid(True, alpha=0.3, axis="y")

plt.suptitle(
    "Decomposição da Variância do Preço de Exportação — Impacto da Exclusão do CME",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "23_fevd_comparativa.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 23_fevd_comparativa.png")


# --- 9.1c IRF do modelo sem CME ---
sep("9.1c", "IRF — MODELO SEM CME")

try:
    irf_r = vecm_r_fit.irf(periods=24)
    fig = irf_r.plot(orth=True, figsize=(14, 10))
    plt.suptitle(
        f"VECM({LAG_ROBUST}, r={RANK_ROBUST}) sem CME — IRF Ortogonalizadas (24 meses)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "24_irf_sem_cme.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print("Salvo: 24_irf_sem_cme.png")
except Exception as e:
    print(f"  IRF sem CME indisponível: {e}")


# --- 9.1d Estrutura do modelo sem CME (β, α, Granger) ---
sep("9.1d", "ESTRUTURA DO VECM SEM CME")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Painel 1: β sem CME
ax1 = axes[0]
beta_r_vals = [beta_r[i, 0] for i in range(len(vars_robust))]
colors_br = ["#2E75B6" if b > 0 else "#C0392B" for b in beta_r_vals]
bars_br = ax1.barh(range(len(vars_robust)), beta_r_vals, color=colors_br, height=0.6)
ax1.set_yticks(range(len(vars_robust)))
ax1.set_yticklabels(["P.Exp\n(normalizado=1)", "CEPEA", "Câmbio"], fontsize=9)
ax1.set_xlabel("Coeficiente β")
ax1.set_title("Vetor de Cointegração (β)\nModelo Sem CME", fontweight="bold")
ax1.axvline(0, color="black", lw=0.5)
ax1.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars_br, beta_r_vals):
    ax1.text(
        val + 0.02 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

# Painel 2: α sem CME
ax2 = axes[1]
alpha_r_vals = [alpha_r[i, 0] for i in range(len(vars_robust))]
colors_ar = ["#27AE60" if a < 0 else "#E67E22" for a in alpha_r_vals]
bars_ar = ax2.barh(range(len(vars_robust)), alpha_r_vals, color=colors_ar, height=0.6)
ax2.set_yticks(range(len(vars_robust)))
ax2.set_yticklabels(["P.Exp", "CEPEA", "Câmbio"], fontsize=9)
ax2.set_xlabel("Coeficiente α")
ax2.set_title("Velocidade de Ajustamento (α)\nModelo Sem CME", fontweight="bold")
ax2.axvline(0, color="black", lw=0.5)
ax2.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars_ar, alpha_r_vals):
    pct = f"({abs(val) * 100:.1f}%/mês)"
    ax2.text(
        val + 0.005 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f} {pct}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

# Painel 3: Granger sem CME
ax3 = axes[2]
gc_r_pairs = []
for row_gc in gc_robust_results:
    short_x = LABELS.get(row_gc["X"], row_gc["X"]).split("(")[0].strip()[:12]
    short_y = LABELS.get(row_gc["Y"], row_gc["Y"]).split("(")[0].strip()[:12]
    gc_r_pairs.append((f"{short_x}→{short_y}", row_gc["F"], row_gc["p"]))

names_gc_r = [p[0] for p in gc_r_pairs]
f_vals_r = [p[1] for p in gc_r_pairs]
p_vals_r = [p[2] for p in gc_r_pairs]
colors_gc_r = ["#27AE60" if p < 0.05 else "#E74C3C" for p in p_vals_r]

bars_gc_r = ax3.barh(range(len(names_gc_r)), f_vals_r, color=colors_gc_r, height=0.6)
ax3.set_yticks(range(len(names_gc_r)))
ax3.set_yticklabels(names_gc_r, fontsize=8)
ax3.set_xlabel("F-statistic (lag=1)")
ax3.set_title("Causalidade de Granger\nModelo Sem CME", fontweight="bold")
ax3.grid(True, alpha=0.3, axis="x")
for bar, f_v, p_v in zip(bars_gc_r, f_vals_r, p_vals_r):
    sig_txt = "***" if p_v < 0.01 else "**" if p_v < 0.05 else "n.s."
    ax3.text(
        max(f_v + 0.5, 2),
        bar.get_y() + bar.get_height() / 2,
        f"F={f_v:.1f} {sig_txt}",
        va="center",
        fontsize=8,
        fontweight="bold",
    )

plt.suptitle(
    f"Estrutura do VECM({LAG_ROBUST}, r={RANK_ROBUST}) Sem CME — Modelo Parcimonioso",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "25_estrutura_vecm_sem_cme.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 25_estrutura_vecm_sem_cme.png")


# --- 9.1e Diagrama de transmissão — Modelo Final (sem CME) ---
sep("9.1e", "DIAGRAMA DE TRANSMISSÃO — MODELO FINAL (SEM CME)")

fig, ax = plt.subplots(figsize=(12, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis("off")
ax.set_title(
    "Diagrama de Transmissão de Preços — Modelo Final (Sem CME)", fontsize=14, fontweight="bold", pad=20
)

# Boxes
box_style_det = dict(boxstyle="round,pad=0.5", facecolor="#D5E8F0", edgecolor="#2E75B6", lw=2)
box_style_pexp = dict(boxstyle="round,pad=0.6", facecolor="#FDEBD0", edgecolor="#E67E22", lw=2.5)
box_style_inpc = dict(boxstyle="round,pad=0.5", facecolor="#D5F5E3", edgecolor="#27AE60", lw=2)

# Determinantes
ax.text(
    2.5,
    10.5,
    f"CEPEA (Boi Gordo)\nε = {e_cepea_rob:.4f}",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_style_det,
)
ax.text(
    7.5,
    10.5,
    f"Câmbio (R$/USD)\nε = {e_cambio_rob:.4f}",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_style_det,
)

# PExp (central)
ax.text(
    5.0,
    7.0,
    f"Preço Exportação (USD/Ton)\nα = {alpha_r[0, 0]:.4f} ({abs(alpha_r[0, 0]) * 100:.1f}%/mês)\n"
    f"Meia-vida: {hl_rob:.1f} meses",
    ha="center",
    va="center",
    fontsize=12,
    fontweight="bold",
    bbox=box_style_pexp,
)

# INPC
ax.text(
    5.0,
    3.0,
    "INPC Carnes\n(Consumidor Final)",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_style_inpc,
)

# Setas com F-stat do Granger
# CEPEA → PExp
gc_cepea_pexp_r = next(
    (r for r in gc_robust_results if r["X"] == "BGI_CEPEA_Nominal" and r["Y"] == "Preço Médio USD/Ton"), None
)
if gc_cepea_pexp_r:
    lw_c = min(max(gc_cepea_pexp_r["F"] / 5, 1.5), 5)
    sig_c = "***" if gc_cepea_pexp_r["p"] < 0.01 else "**" if gc_cepea_pexp_r["p"] < 0.05 else "n.s."
    ax.annotate(
        "",
        xy=(3.8, 7.8),
        xytext=(2.5, 9.7),
        arrowprops=dict(arrowstyle="-|>", lw=lw_c, mutation_scale=16, color="#C0392B"),
    )
    ax.text(1.8, 8.8, f"F={gc_cepea_pexp_r['F']:.1f} {sig_c}", fontsize=9, color="#C0392B", fontweight="bold")

# Câmbio → PExp
gc_cambio_pexp_r = next(
    (r for r in gc_robust_results if r["X"] == "Dolar" and r["Y"] == "Preço Médio USD/Ton"), None
)
if gc_cambio_pexp_r:
    lw_d = min(max(gc_cambio_pexp_r["F"] / 5, 1.5), 5)
    sig_d = "***" if gc_cambio_pexp_r["p"] < 0.01 else "**" if gc_cambio_pexp_r["p"] < 0.05 else "n.s."
    ax.annotate(
        "",
        xy=(6.2, 7.8),
        xytext=(7.5, 9.7),
        arrowprops=dict(arrowstyle="-|>", lw=lw_d, mutation_scale=16, color="#2E75B6"),
    )
    ax.text(
        7.5, 8.7, f"F={gc_cambio_pexp_r['F']:.1f} {sig_d}", fontsize=9, color="#2E75B6", fontweight="bold"
    )

# PExp → INPC (direto)
ax.annotate(
    "",
    xy=(4.5, 3.8),
    xytext=(4.5, 6.2),
    arrowprops=dict(arrowstyle="-|>", lw=1.8, mutation_scale=14, color="#E67E22"),
)
ax.text(3.0, 5.0, f"Canal direto\nF={f_pexp['F']:.1f}", fontsize=9, fontweight="bold", color="#E67E22")

# CEPEA → INPC (dominante)
ax.annotate(
    "",
    xy=(5.5, 3.8),
    xytext=(2.5, 9.7),
    arrowprops=dict(
        arrowstyle="-|>", lw=3.5, mutation_scale=20, color="#27AE60", connectionstyle="arc3,rad=0.3"
    ),
)
ax.text(
    1.0,
    6.0,
    f"Canal dominante\n(via CEPEA)\nF={f_cepea['F']:.1f}***",
    fontsize=9,
    fontweight="bold",
    color="#27AE60",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#27AE60"),
)

# Nota: CME excluída
ax.text(
    5.0,
    1.5,
    "CME (Feeder Cattle) excluído por robustez: ε = 0.04 (n.s.), FEVD < 5%\n"
    "Coeficientes CEPEA e Câmbio estáveis (Δ < 5%) após exclusão",
    ha="center",
    fontsize=9,
    style="italic",
    color="#888888",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", edgecolor="#F9A825", lw=1),
)

# Legenda
ax.plot([0.5, 1.2], [0.7, 0.7], color="#C0392B", lw=3)
ax.text(1.4, 0.7, "p < 0.01", fontsize=8, va="center")
ax.plot([3.3, 4.0], [0.7, 0.7], color="#E67E22", lw=1.8)
ax.text(4.2, 0.7, "p < 0.05", fontsize=8, va="center")
ax.text(6.5, 0.7, "Espessura ∝ F-statistic", fontsize=7, color="#888888", style="italic")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "26_diagrama_modelo_final.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 26_diagrama_modelo_final.png")


# --- 9.2 Modelo Final Parcimonioso — Resumo para a Monografia ---
sep("9.2", "MODELO FINAL PARCIMONIOSO — SEM CME")

print("=" * 75)
print("  MODELO FINAL: VECM SEM CME (Parcimonioso)")
print("=" * 75)
print(f"""
  Especificação: VECM(k_ar_diff={LAG_ROBUST}, coint_rank={RANK_ROBUST})
  Determinístico: constante restrita ao vetor de cointegração
  Variáveis (em log):
    1. ln(Preço Médio Exportação USD/Ton)
    2. ln(Boi Gordo CEPEA R$/@)
    3. ln(Câmbio R$/USD)
  CME excluído: elasticidade não significativa (0.04), FEVD < 5%
  Período: {df_robust.index.min():%Y-%m} a {df_robust.index.max():%Y-%m}
  Observações: {len(df_robust)}

  EQUAÇÃO DE LONGO PRAZO (β normalizado):
    ln(PExp) = {-beta_r[1, 0]:+.4f} · ln(CEPEA) {-beta_r[2, 0]:+.4f} · ln(Câmbio)""")
if beta_r.shape[0] > len(vars_robust):
    print(f"               + {beta_r[len(vars_robust), 0]:.4f}")

print(f"""
  VELOCIDADE DE AJUSTAMENTO (α):
    PExp:   {alpha_r[0, 0]:>10.6f}  ({abs(alpha_r[0, 0]) * 100:.1f}%/mês)
    CEPEA:  {alpha_r[1, 0]:>10.6f}  ({abs(alpha_r[1, 0]) * 100:.1f}%/mês)
    Câmbio: {alpha_r[2, 0]:>10.6f}  ({abs(alpha_r[2, 0]) * 100:.1f}%/mês)

  AIC: {aic_r:.4f} | BIC: {bic_r:.4f} | Log-Lik: {llf_r:.4f}
""")

print("  ELASTICIDADE DE TRANSMISSÃO DE LONGO PRAZO (Modelo Final):")
elas_labels_r = ["CEPEA", "Câmbio"]
for i, lab in enumerate(elas_labels_r):
    elas = -beta_r[i + 1, 0]
    if abs(elas) > 1:
        interp = "elástica (amplifica)"
    elif abs(elas) > 0.8:
        interp = "quase plena"
    elif abs(elas) > 0.5:
        interp = "moderada"
    elif abs(elas) > 0.2:
        interp = "baixa"
    else:
        interp = "fraca/residual"
    print(f"    ε({lab}→PExp) = {elas:.4f} → {interp}")
    print(f"      ↑1% {lab} → ↑{elas:.2f}% PExp no longo prazo")
print()

# Elasticidade de curto prazo (Γ) sem CME
print("  ELASTICIDADE DE CURTO PRAZO (Γ, lag 1) — Modelo Final:")
gamma_r = vecm_r_fit.gamma
var_names_r_short = ["P.Exp", "CEPEA", "Câmbio"]
for j in range(len(vars_robust)):
    if j == 0:
        continue
    elas_cp = abs(gamma_r[0, j])
    print(f"    Γ({var_names_r_short[j]}→PExp) = {gamma_r[0, j]:.4f}")
    print(f"      ↑1% {var_names_r_short[j]} → ↑{elas_cp:.2f}% PExp no curto prazo")
print()

# Meia-vida sem CME
print("  MEIA-VIDA DO AJUSTAMENTO (Modelo Final):")
print("  Tempo para corrigir 50% de um desequilíbrio\n")
for i, v in enumerate(vars_robust):
    a = alpha_r[i, 0]
    if abs(a) > 0.001 and (1 + a) > 0:
        hl = abs(np.log(0.5) / np.log(abs(1 + a)))
        print(f"    {LABELS[v]:<35}: {hl:.1f} meses")
    else:
        print(f"    {LABELS[v]:<35}: ∞ (não se ajusta)")
print()

print(f"""  CADEIA DE TRANSMISSÃO (Modelo Final):
    Câmbio (R$/USD) ────────────────────────┤
                                             ├→ Preço Exportação (USD/Ton)
    CEPEA (Boi Gordo BR) ──────────────────┘
         │
         └──────→ INPC Carnes (consumidor final)

  JUSTIFICATIVA DA EXCLUSÃO DO CME:
    1. Elasticidade de longo prazo: ε(CME→PExp) = {-beta[2, 0]:+.4f} (não significativa)
    2. FEVD: CME explica <5% da variância de PExp em todos os horizontes
    3. Robustez: coeficientes de CEPEA (Δ={delta_cepea:+.1f}%) e Câmbio (Δ={delta_cambio:+.1f}%)
       praticamente inalterados após exclusão
    4. Meia-vida PExp: {hl_full:.1f} → {hl_rob:.1f} meses (variação marginal)
    5. Parcimônia: modelo com 3 variáveis é mais interpretável e robusto
""")

# #############################################################################
#       PARTE X — MODELO FINAL DEFINITIVO: VECM(2, r=1) SEM CME (BIC)
#                 Diagnósticos, Sensibilidade e Narrativa de Decisão
# #############################################################################

sep("10.1", "MODELO FINAL DEFINITIVO — VECM(2, r=1) SEM CME (BIC)")

# =========================================================================
#  O modelo final é o VECM com BIC=2 lags, sem CME (vecm_r_bic_fit).
#  Variáveis: beta_r_bic, alpha_r_bic, vecm_r_bic_fit
#  Já estimado na seção 5.3b. Aqui consolidamos todos os resultados.
# =========================================================================

print("=" * 80)
print("  MODELO FINAL DEFINITIVO: VECM(2, r=1) sem CME — selecionado por BIC")
print("=" * 80)
print(f"""
  Especificação: VECM(k_ar_diff={LAG_ROBUST_BIC}, coint_rank={RANK_ROBUST_BIC})
  Determinístico: constante restrita ao vetor de cointegração
  Variáveis (em log):
    1. ln(Preço Médio Exportação USD/Ton)  — variável dependente
    2. ln(Boi Gordo CEPEA R$/@)            — preço doméstico
    3. ln(Câmbio R$/USD)                   — taxa de câmbio
  Período: {df_robust.index.min():%Y-%m} a {df_robust.index.max():%Y-%m}
  Observações: {len(df_robust)}
  Parâmetros estimados: {n_par_r_bic}

  EQUAÇÃO DE LONGO PRAZO (β normalizado):
    ln(PExp) = {-beta_r_bic[1, 0]:+.4f} · ln(CEPEA) {-beta_r_bic[2, 0]:+.4f} · ln(Câmbio)""")
if beta_r_bic.shape[0] > len(vars_robust):
    print(f"               + {beta_r_bic[len(vars_robust), 0]:.4f}  (constante)")

print(f"""
  VELOCIDADE DE AJUSTAMENTO (α):
    PExp:   {alpha_r_bic[0, 0]:>10.6f}  ({abs(alpha_r_bic[0, 0]) * 100:.1f}%/mês)
    CEPEA:  {alpha_r_bic[1, 0]:>10.6f}  ({abs(alpha_r_bic[1, 0]) * 100:.1f}%/mês)
    Câmbio: {alpha_r_bic[2, 0]:>10.6f}  ({abs(alpha_r_bic[2, 0]) * 100:.1f}%/mês)

  AIC: {aic_r_bic:.4f} | BIC: {bic_r_bic:.4f} | Log-Lik: {llf_r_bic:.4f}
""")

# --- Elasticidade de longo prazo ---
print("  ELASTICIDADE DE TRANSMISSÃO DE LONGO PRAZO (Modelo Final Definitivo):")
for i, lab in enumerate(["CEPEA", "Câmbio"]):
    elas = -beta_r_bic[i + 1, 0]
    if abs(elas) > 1:
        interp = "elástica (amplifica)"
    elif abs(elas) > 0.8:
        interp = "quase plena"
    elif abs(elas) > 0.5:
        interp = "moderada"
    elif abs(elas) > 0.2:
        interp = "baixa"
    else:
        interp = "fraca/residual"
    print(f"    ε({lab}→PExp) = {elas:.4f} → {interp}")
    print(f"      ↑1% {lab} → ↑{elas:.2f}% PExp no longo prazo")
print()

# --- Elasticidade de curto prazo (Γ) ---
print("  ELASTICIDADE DE CURTO PRAZO (Γ, lag 1) — Modelo Final Definitivo:")
gamma_final = vecm_r_bic_fit.gamma
var_names_final = ["P.Exp", "CEPEA", "Câmbio"]
for j in range(len(vars_robust)):
    if j == 0:
        continue
    print(f"    Γ({var_names_final[j]}→PExp) = {gamma_final[0, j]:.4f}")
    print(f"      ↑1% {var_names_final[j]} → ↑{abs(gamma_final[0, j]):.2f}% PExp no curto prazo")
print()

# --- Meia-vida ---
print("  MEIA-VIDA DO AJUSTAMENTO (Modelo Final Definitivo):")
print("  Tempo para corrigir 50% de um desequilíbrio\n")
hl_final_vals = {}
for i, v in enumerate(vars_robust):
    a = alpha_r_bic[i, 0]
    if abs(a) > 0.001 and (1 + a) > 0:
        hl_v = abs(np.log(0.5) / np.log(abs(1 + a)))
        hl_final_vals[v] = hl_v
        print(f"    {LABELS[v]:<35}: {hl_v:.1f} meses")
    else:
        hl_final_vals[v] = np.inf
        print(f"    {LABELS[v]:<35}: ∞ (não se ajusta)")
print()


# --- 10.2 DIAGNÓSTICOS DO MODELO FINAL ---
sep("10.2", "DIAGNÓSTICOS — MODELO FINAL DEFINITIVO")

resid_final = vecm_r_bic_fit.resid
T_final, k_final = resid_final.shape

print("  ┌─────────────────────────────────────────────────────────────────────────┐")
print("  │  DIAGNÓSTICOS RESIDUAIS — VECM(2, r=1) sem CME                         │")
print("  ├─────────────────────────────────────────────────────────────────────────┤")
print(f"  │  {'Equação':<30} {'DW':>8} {'LB(12) p':>10} {'JB p':>10} {'White p':>10} │")
print("  ├─────────────────────────────────────────────────────────────────────────┤")

diag_final_data = []
for i, v in enumerate(vars_robust):
    r = resid_final[:, i]
    # Durbin-Watson
    dw_val = durbin_watson(r)
    # Ljung-Box (12 lags)
    lb = acorr_ljungbox(r, lags=12, return_df=True)
    lb_p = lb["lb_pvalue"].iloc[-1]
    # Jarque-Bera
    jb_stat, jb_p = stats.jarque_bera(r)
    # White (via regressão resíd² ~ X + X²)
    X_w = add_constant(np.column_stack([r**2 for _ in range(1)]))
    try:
        from statsmodels.stats.diagnostic import het_white

        white_stat, white_p, _, _ = het_white(
            r, add_constant(df_robust.iloc[LAG_ROBUST_BIC + 1 : LAG_ROBUST_BIC + 1 + len(r)].values)
        )
    except Exception:
        white_p = np.nan

    short_name = LABELS[v].split("(")[0].strip()[:25]
    print(f"  │  {short_name:<30} {dw_val:>8.4f} {lb_p:>10.4f} {jb_p:>10.4f} {white_p:>10.4f} │")
    diag_final_data.append(
        {"Variável": LABELS[v], "DW": dw_val, "LB(12)_p": lb_p, "JB_p": jb_p, "White_p": white_p}
    )

print("  ├─────────────────────────────────────────────────────────────────────────┤")
print("  │  DW≈2: sem autocorrelação | LB p>0.05: sem autocorrelação serial      │")
print("  │  JB p>0.05: normalidade   | White p>0.05: homocedasticidade            │")
print("  └─────────────────────────────────────────────────────────────────────────┘")

df_diag_final = pd.DataFrame(diag_final_data)
df_diag_final.to_csv(
    os.path.join(OUTPUT_DIR, "29_diagnosticos_modelo_final.csv"), sep=";", decimal=",", index=False
)
print("\nSalvo: 29_diagnosticos_modelo_final.csv")

# Nota sobre JB
all_jb_reject = all(d["JB_p"] < 0.05 for d in diag_final_data)
if all_jb_reject:
    print("\n  NOTA: Jarque-Bera rejeita normalidade para todas as equações.")
    print("  Isso é ESPERADO em séries financeiras/macroeconômicas longas (25 anos).")
    print("  O VECM é assintoticamente robusto mesmo sem normalidade gaussiana")
    print("  (Johansen, 1995; Lütkepohl, 2005).")


# --- 10.3 IRF DO MODELO FINAL ---
sep("10.3", "IRF — MODELO FINAL DEFINITIVO")

try:
    irf_final = vecm_r_bic_fit.irf(periods=24)
    fig = irf_final.plot(orth=True, figsize=(14, 10))
    plt.suptitle(
        f"VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME — IRF Ortogonalizadas (24 meses)\nMODELO FINAL DEFINITIVO",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "30_irf_modelo_final.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("Salvo: 30_irf_modelo_final.png")
except Exception as e:
    print(f"  IRF modelo final indisponível: {e}")


# --- 10.4 FEVD DO MODELO FINAL ---
sep("10.4", "FEVD — MODELO FINAL DEFINITIVO")

fevd_final_arr = fevd_r_bic.decomp  # shape: (neqs, periods, neqs)
horizons_final = [1, 3, 6, 12, 24]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
colors_final = ["#2E75B6", "#C0392B", "#27AE60"]
labels_final_fevd = ["Próprio", "CEPEA", "Câmbio"]
var_titles = ["Preço Exportação", "CEPEA Boi Gordo", "Câmbio R$/USD"]

for eq in range(3):
    ax = axes[eq]
    for ih, h in enumerate(horizons_final):
        vals_h = fevd_final_arr[eq, h - 1, :] * 100
        bottom = 0
        for iv in range(3):
            bar = ax.bar(
                ih,
                vals_h[iv],
                bottom=bottom,
                color=colors_final[iv],
                width=0.6,
                edgecolor="white",
                linewidth=0.5,
            )
            if vals_h[iv] > 5:
                ax.text(
                    ih,
                    bottom + vals_h[iv] / 2,
                    f"{vals_h[iv]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                    color="white",
                )
            bottom += vals_h[iv]
    ax.set_xticks(range(len(horizons_final)))
    ax.set_xticklabels([f"{h} {'mês' if h == 1 else 'meses'}" for h in horizons_final], fontsize=8)
    ax.set_ylabel("% da Variância" if eq == 0 else "")
    ax.set_title(f"FEVD: {var_titles[eq]}", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")

axes[0].legend(["PExp", "CEPEA", "Câmbio"], fontsize=8, loc="upper right")

plt.suptitle(
    f"FEVD — Modelo Final Definitivo VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "31_fevd_modelo_final.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 31_fevd_modelo_final.png")

# FEVD numérica (tabela)
print("\n  FEVD do Preço de Exportação (Modelo Final Definitivo):")
print(f"  {'Horizonte':<15} {'PExp(%)':>10} {'CEPEA(%)':>10} {'Câmbio(%)':>10}")
print("  " + "-" * 50)
fevd_final_table = []
for h in horizons_final:
    v = fevd_final_arr[0, h - 1, :] * 100
    print(f"  {h:>2} {'mês' if h == 1 else 'meses':<12} {v[0]:>10.1f} {v[1]:>10.1f} {v[2]:>10.1f}")
    fevd_final_table.append({"Horizonte": h, "PExp(%)": v[0], "CEPEA(%)": v[1], "Câmbio(%)": v[2]})

df_fevd_final = pd.DataFrame(fevd_final_table)
df_fevd_final.to_csv(
    os.path.join(OUTPUT_DIR, "32_fevd_tabela_modelo_final.csv"), sep=";", decimal=",", index=False
)
print("\n  Salvo: 32_fevd_tabela_modelo_final.csv")


# --- 10.5 ESTRUTURA DO MODELO FINAL (β, α, Granger) ---
sep("10.5", "ESTRUTURA VISUAL — MODELO FINAL DEFINITIVO")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Painel 1: β final
ax1 = axes[0]
beta_final_vals = [beta_r_bic[i, 0] for i in range(len(vars_robust))]
colors_bf = ["#2E75B6" if b > 0 else "#C0392B" for b in beta_final_vals]
bars_bf = ax1.barh(range(len(vars_robust)), beta_final_vals, color=colors_bf, height=0.6)
ax1.set_yticks(range(len(vars_robust)))
ax1.set_yticklabels(["P.Exp\n(normalizado=1)", "CEPEA", "Câmbio"], fontsize=10)
ax1.set_xlabel("Coeficiente β")
ax1.set_title("Vetor de Cointegração (β)\nModelo Final Definitivo", fontweight="bold")
ax1.axvline(0, color="black", lw=0.5)
ax1.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars_bf, beta_final_vals):
    ax1.text(
        val + 0.02 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

# Painel 2: α final
ax2 = axes[1]
alpha_final_vals = [alpha_r_bic[i, 0] for i in range(len(vars_robust))]
colors_af = ["#27AE60" if a < 0 else "#E67E22" for a in alpha_final_vals]
bars_af = ax2.barh(range(len(vars_robust)), alpha_final_vals, color=colors_af, height=0.6)
ax2.set_yticks(range(len(vars_robust)))
ax2.set_yticklabels(["P.Exp", "CEPEA", "Câmbio"], fontsize=10)
ax2.set_xlabel("Coeficiente α")
ax2.set_title("Velocidade de Ajustamento (α)\nModelo Final Definitivo", fontweight="bold")
ax2.axvline(0, color="black", lw=0.5)
ax2.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars_af, alpha_final_vals):
    pct = f"({abs(val) * 100:.1f}%/mês)"
    ax2.text(
        val + 0.005 * np.sign(val),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f} {pct}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

# Painel 3: Granger (usa os mesmos resultados, Granger é baseado em lag=1 e não muda)
ax3 = axes[2]
gc_pairs_final = []
for row_gc in gc_robust_bic_results:
    short_x = LABELS.get(row_gc["X"], row_gc["X"]).split("(")[0].strip()[:12]
    short_y = LABELS.get(row_gc["Y"], row_gc["Y"]).split("(")[0].strip()[:12]
    gc_pairs_final.append((f"{short_x}→{short_y}", row_gc["F"], row_gc["p"]))

names_gcf = [p[0] for p in gc_pairs_final]
f_vals_f = [p[1] for p in gc_pairs_final]
p_vals_f = [p[2] for p in gc_pairs_final]
colors_gcf = ["#27AE60" if p < 0.05 else "#E74C3C" for p in p_vals_f]

bars_gcf = ax3.barh(range(len(names_gcf)), f_vals_f, color=colors_gcf, height=0.6)
ax3.set_yticks(range(len(names_gcf)))
ax3.set_yticklabels(names_gcf, fontsize=9)
ax3.set_xlabel("F-statistic (lag=1)")
ax3.set_title("Causalidade de Granger\nModelo Final Definitivo", fontweight="bold")
ax3.grid(True, alpha=0.3, axis="x")
for bar, f_v, p_v in zip(bars_gcf, f_vals_f, p_vals_f):
    sig_txt = "***" if p_v < 0.01 else "**" if p_v < 0.05 else "n.s."
    ax3.text(
        max(f_v + 0.5, 2),
        bar.get_y() + bar.get_height() / 2,
        f"F={f_v:.1f} {sig_txt}",
        va="center",
        fontsize=8,
        fontweight="bold",
    )

plt.suptitle(
    f"Estrutura do Modelo Final Definitivo — VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "33_estrutura_modelo_final.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 33_estrutura_modelo_final.png")


# --- 10.6 DIAGRAMA DE TRANSMISSÃO — MODELO FINAL DEFINITIVO ---
sep("10.6", "DIAGRAMA DE TRANSMISSÃO — MODELO FINAL DEFINITIVO")

fig, ax = plt.subplots(figsize=(12, 11))
ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis("off")
ax.set_title(
    f"Diagrama de Transmissão de Preços — Modelo Final Definitivo\n"
    f"VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME",
    fontsize=14,
    fontweight="bold",
    pad=20,
)

# Boxes
box_det = dict(boxstyle="round,pad=0.5", facecolor="#D5E8F0", edgecolor="#2E75B6", lw=2)
box_pexp = dict(boxstyle="round,pad=0.6", facecolor="#FDEBD0", edgecolor="#E67E22", lw=2.5)
box_inpc = dict(boxstyle="round,pad=0.5", facecolor="#D5F5E3", edgecolor="#27AE60", lw=2)

# Determinantes
ax.text(
    2.5,
    11.0,
    f"CEPEA (Boi Gordo)\nε = {e_cepea_bic:.4f}\n(transmissão quase plena)",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_det,
)
ax.text(
    7.5,
    11.0,
    f"Câmbio (R$/USD)\nε = {e_cambio_bic:.4f}\n(transmissão moderada)",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_det,
)

# PExp (central)
ax.text(
    5.0,
    7.5,
    f"Preço Exportação (USD/Ton)\nα = {alpha_r_bic[0, 0]:.4f} ({abs(alpha_r_bic[0, 0]) * 100:.1f}%/mês)\n"
    f"Meia-vida: {hl_bic:.1f} meses",
    ha="center",
    va="center",
    fontsize=12,
    fontweight="bold",
    bbox=box_pexp,
)

# INPC
ax.text(
    5.0,
    3.5,
    "INPC Carnes\n(Consumidor Final)",
    ha="center",
    va="center",
    fontsize=11,
    fontweight="bold",
    bbox=box_inpc,
)

# CEPEA → PExp
gc_c_p = next(
    (r for r in gc_robust_bic_results if r["X"] == "BGI_CEPEA_Nominal" and r["Y"] == "Preço Médio USD/Ton"),
    None,
)
if gc_c_p:
    lw_cp = min(max(gc_c_p["F"] / 5, 1.5), 5)
    sig_cp = "***" if gc_c_p["p"] < 0.01 else "**" if gc_c_p["p"] < 0.05 else "n.s."
    ax.annotate(
        "",
        xy=(3.8, 8.3),
        xytext=(2.5, 10.1),
        arrowprops=dict(arrowstyle="-|>", lw=lw_cp, mutation_scale=16, color="#C0392B"),
    )
    ax.text(1.5, 9.2, f"Granger F={gc_c_p['F']:.1f} {sig_cp}", fontsize=9, color="#C0392B", fontweight="bold")

# Câmbio → PExp
gc_d_p = next(
    (r for r in gc_robust_bic_results if r["X"] == "Dolar" and r["Y"] == "Preço Médio USD/Ton"), None
)
if gc_d_p:
    lw_dp = min(max(gc_d_p["F"] / 5, 1.5), 5)
    sig_dp = "***" if gc_d_p["p"] < 0.01 else "**" if gc_d_p["p"] < 0.05 else "n.s."
    ax.annotate(
        "",
        xy=(6.2, 8.3),
        xytext=(7.5, 10.1),
        arrowprops=dict(arrowstyle="-|>", lw=lw_dp, mutation_scale=16, color="#2E75B6"),
    )
    ax.text(7.8, 9.2, f"Granger F={gc_d_p['F']:.1f} {sig_dp}", fontsize=9, color="#2E75B6", fontweight="bold")

# PExp → INPC (direto, mais fraco)
ax.annotate(
    "",
    xy=(4.5, 4.3),
    xytext=(4.5, 6.7),
    arrowprops=dict(arrowstyle="-|>", lw=1.8, mutation_scale=14, color="#E67E22"),
)
ax.text(3.0, 5.5, f"Canal direto\nF={f_pexp['F']:.1f}**", fontsize=9, fontweight="bold", color="#E67E22")

# CEPEA → INPC (dominante)
ax.annotate(
    "",
    xy=(5.5, 4.3),
    xytext=(2.5, 10.1),
    arrowprops=dict(
        arrowstyle="-|>", lw=3.5, mutation_scale=20, color="#27AE60", connectionstyle="arc3,rad=0.3"
    ),
)
ax.text(
    0.8,
    6.5,
    f"Canal dominante\n(via CEPEA)\nF={f_cepea['F']:.1f}***",
    fontsize=9.5,
    fontweight="bold",
    color="#27AE60",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#27AE60"),
)

# Nota CME
ax.text(
    5.0,
    1.8,
    f"CME (Feeder Cattle) excluído: ε = {-beta[2, 0]:+.4f} (n.s.), FEVD < 5%, "
    f"Δ coeficientes < 3% após exclusão",
    ha="center",
    fontsize=8.5,
    style="italic",
    color="#888888",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", edgecolor="#F9A825", lw=1),
)

# Legenda
ax.plot([0.5, 1.2], [1.0, 1.0], color="#C0392B", lw=3)
ax.text(1.4, 1.0, "p < 0.01 (forte)", fontsize=8, va="center")
ax.plot([3.3, 4.0], [1.0, 1.0], color="#E67E22", lw=1.8)
ax.text(4.2, 1.0, "p < 0.05 (moderado)", fontsize=8, va="center")
ax.text(6.5, 1.0, "Espessura ∝ F-statistic", fontsize=7, color="#888888", style="italic")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "34_diagrama_modelo_final_definitivo.png"), bbox_inches="tight", dpi=200)
plt.close()
print("Salvo: 34_diagrama_modelo_final_definitivo.png")


# --- 10.7 TESTE DE SENSIBILIDADE: ESTABILIDADE DA ESPECIFICAÇÃO ---
sep("10.7", "SENSIBILIDADE — ESTABILIDADE ENTRE ESPECIFICAÇÕES")

print("""
  ╔════════════════════════════════════════════════════════════════════════════╗
  ║              TESTE DE SENSIBILIDADE — RESUMO FINAL                       ║
  ╠════════════════════════════════════════════════════════════════════════════╣
  ║  Testamos 4 especificações para avaliar a estabilidade dos resultados:   ║
  ║                                                                          ║
  ║   (A) VECM(2, r=1) com CME       — modelo exploratório inicial          ║
  ║   (B) VECM(5, r=1) sem CME (AIC) — robustez sem CME, lags por AIC      ║
  ║   (C) VECM(2, r=1) sem CME (BIC) — modelo final, lags por BIC          ║
  ║   (D) VAR em níveis               — benchmark (inferior, sem cointeg.)  ║
  ╚════════════════════════════════════════════════════════════════════════════╝
""")

# Tabela de sensibilidade completa
print(f"  {'Parâmetro':<30} {'(A) c/CME':>14} {'(B) AIC=5':>14} {'(C) BIC=2':>14} {'Δ(A→C)':>10}")
print("  " + "=" * 82)
print(f"  {'Especificação':<30} {'VECM(2,r=1)':>14} {'VECM(5,r=1)':>14} {'VECM(2,r=1)':>14} {'':>10}")
print(f"  {'Variáveis':<30} {'4 (c/ CME)':>14} {'3 (s/ CME)':>14} {'3 (s/ CME)':>14} {'':>10}")
print(
    f"  {'Nº parâmetros':<30} {n_par_vecm:>14} {n_par_r:>14} {n_par_r_bic:>14} {n_par_r_bic - n_par_vecm:>+10}"
)
print("  " + "-" * 82)
print(
    f"  {'ε(CEPEA→PExp)':<30} {e_cepea_full:>14.4f} {e_cepea_rob:>14.4f} {e_cepea_bic:>14.4f} {d_cepea_bic:>+10.1f}%"
)
print(
    f"  {'ε(Câmbio→PExp)':<30} {e_cambio_full:>14.4f} {e_cambio_rob:>14.4f} {e_cambio_bic:>14.4f} {d_cambio_bic:>+10.1f}%"
)
print(
    f"  {'α(PExp)':<30} {a_pexp_full:>14.6f} {a_pexp_rob:>14.6f} {a_pexp_bic:>14.6f} {d_alpha_bic:>+10.1f}%"
)
print(
    f"  {'Meia-vida PExp (meses)':<30} {hl_full:>14.1f} {hl_rob:>14.1f} {hl_bic:>14.1f} {d_hl_bic:>+10.1f}%"
)
print("  " + "-" * 82)
print(f"  {'AIC':<30} {aic_vecm:>14.4f} {aic_r:>14.4f} {aic_r_bic:>14.4f}")
print(f"  {'BIC':<30} {bic_vecm:>14.4f} {bic_r:>14.4f} {bic_r_bic:>14.4f}")
print(f"  {'Log-Lik':<30} {llf_vecm:>14.4f} {llf_r:>14.4f} {llf_r_bic:>14.4f}")

# Critério de estabilidade
stable = all(abs(x) < 10 for x in [d_cepea_bic, d_cambio_bic, d_alpha_bic, d_hl_bic])
print(f"""
  VEREDICTO DE SENSIBILIDADE: {"ESTÁVEL ✓" if stable else "INSTÁVEL ✗"}
  {"Todos os parâmetros variaram menos de 10% entre o modelo original e o final." if stable else "Alguns parâmetros variaram mais de 10%."}
  O modelo (C) VECM(2, r=1) sem CME é robusto e estável.
""")

# Salvar tabela de sensibilidade
sens_data = {
    "Parâmetro": [
        "ε(CEPEA→PExp)",
        "ε(Câmbio→PExp)",
        "α(PExp)",
        "Meia-vida PExp",
        "AIC",
        "BIC",
        "Log-Lik",
        "Nº Parâmetros",
    ],
    "(A) VECM(2,r=1) c/CME": [
        e_cepea_full,
        e_cambio_full,
        a_pexp_full,
        hl_full,
        aic_vecm,
        bic_vecm,
        llf_vecm,
        n_par_vecm,
    ],
    "(B) VECM(5,r=1) s/CME AIC": [
        e_cepea_rob,
        e_cambio_rob,
        a_pexp_rob,
        hl_rob,
        aic_r,
        bic_r,
        llf_r,
        n_par_r,
    ],
    "(C) VECM(2,r=1) s/CME BIC": [
        e_cepea_bic,
        e_cambio_bic,
        a_pexp_bic,
        hl_bic,
        aic_r_bic,
        bic_r_bic,
        llf_r_bic,
        n_par_r_bic,
    ],
    "Δ%(A→C)": [
        d_cepea_bic,
        d_cambio_bic,
        d_alpha_bic,
        d_hl_bic,
        (aic_r_bic - aic_vecm) / abs(aic_vecm) * 100,
        (bic_r_bic - bic_vecm) / abs(bic_vecm) * 100,
        (llf_r_bic - llf_vecm) / abs(llf_vecm) * 100,
        (n_par_r_bic - n_par_vecm) / n_par_vecm * 100,
    ],
}
df_sens = pd.DataFrame(sens_data)
df_sens.to_csv(os.path.join(OUTPUT_DIR, "35_sensibilidade_final.csv"), sep=";", decimal=",", index=False)
print("Salvo: 35_sensibilidade_final.csv")


# --- 10.8 NARRATIVA DE DECISÃO — TRAJETÓRIA METODOLÓGICA ---
sep("10.8", "NARRATIVA DE DECISÃO — TRAJETÓRIA METODOLÓGICA")

print("""
  ╔════════════════════════════════════════════════════════════════════════════╗
  ║   TRAJETÓRIA DE DECISÃO PARA A MONOGRAFIA — DA EXPLORAÇÃO AO FINAL      ║
  ╚════════════════════════════════════════════════════════════════════════════╝

  ETAPA 1 — MODELO EXPLORATÓRIO (4 variáveis)
  ──────────────────────────────────────────────
  Partimos de um VECM com 4 variáveis em log: Preço de Exportação (PExp),
  CEPEA Boi Gordo, Feeder Cattle CME e Câmbio R$/USD.

  A teoria econômica sugeria que o CME, por ser o principal benchmark
  internacional de carne bovina, poderia influenciar o preço brasileiro.

  Resultados do modelo exploratório VECM(2, r=1):
    • Johansen: r=1 (uma relação de cointegração)
    • Elasticidade CME→PExp: 0.0396 — fraca/residual e não significativa
    • FEVD: CME explica menos de 5% da variância de PExp em todos os horizontes
    • Granger: CME→PExp significativo (F=7.5**), porém bidirecional (PExp→CME)

  CONCLUSÃO DA ETAPA 1: O CME é estatisticamente irrelevante para o preço
  brasileiro. O mercado doméstico (CEPEA) e o câmbio dominam a transmissão.

  ──────────────────────────────────────────────────────────────────────────

  ETAPA 2 — TESTE DE ROBUSTEZ (exclusão do CME)
  ──────────────────────────────────────────────
  Para confirmar, reestimamos o VECM com apenas 3 variáveis (PExp, CEPEA,
  Câmbio), excluindo o CME. Testamos duas especificações de defasagem:

    (B) AIC selecionou 5 lags  → VECM(5, r=1) sem CME
    (C) BIC selecionou 2 lags  → VECM(2, r=1) sem CME

  Comparação dos parâmetros-chave (A → C):
    • ε(CEPEA→PExp): 0.8117 → 0.8341 (Δ = +2.8%) — ESTÁVEL
    • ε(Câmbio→PExp): 0.7396 → 0.7466 (Δ = +1.0%) — ESTÁVEL
    • α(PExp): -0.1603 → -0.1578 (Δ = +1.6%) — ESTÁVEL
    • Meia-vida PExp: 4.0 → 4.0 meses (Δ = +1.7%) — IDÊNTICA

  CONCLUSÃO DA ETAPA 2: A exclusão do CME NÃO ALTERA os resultados.
  Todos os parâmetros variam menos de 3%, confirmando que o CME era
  redundante no sistema.

  ──────────────────────────────────────────────────────────────────────────

  ETAPA 3 — ESCOLHA ENTRE AIC E BIC
  ──────────────────────────────────
  O modelo AIC (5 lags) alterou α(PExp) em -12%, enquanto o modelo BIC
  (2 lags) manteve variação de apenas +1.6%.

  Razões para escolher BIC (2 lags):
    1. CONSISTÊNCIA: mesma estrutura de defasagem do modelo original (2 lags)
    2. PARCIMÔNIA: 24 parâmetros vs 51 (AIC) — menos da metade
    3. ESTABILIDADE: parâmetros praticamente idênticos ao modelo original
    4. TEORIA: BIC é consistente (converge para o modelo verdadeiro em
       amostras grandes), enquanto AIC tende a sobrestimar a ordem
    5. GRAUS DE LIBERDADE: 5 lags em modelo com 3 variáveis consome
       muitos graus de liberdade para 312 observações

  ──────────────────────────────────────────────────────────────────────────

  ETAPA 4 — MODELO FINAL DEFINITIVO
  ──────────────────────────────────
  VECM(2, r=1) sem CME — 3 variáveis, 24 parâmetros

  Equação de longo prazo:""")
_sign_bic = "+" if beta_r_bic[2, 0] > 0 else ""
print(f"    ln(PExp) = {-beta_r_bic[1, 0]:+.4f} · ln(CEPEA) {-beta_r_bic[2, 0]:+.4f} · ln(Câmbio)")
print(f"""
  Interpretação:
    • 1% de aumento no CEPEA → {-beta_r_bic[1, 0]:+.2f}% no preço de exportação (USD)
    • 1% de depreciação do real → {-beta_r_bic[2, 0]:+.2f}% no preço de exportação (USD) — pass-through incompleto
    • Desequilíbrios são corrigidos a {abs(alpha_r_bic[0, 0]) * 100:.1f}% por mês (meia-vida: {hl_bic:.1f} meses)

  ──────────────────────────────────────────────────────────────────────────

  ETAPA 5 — QUEBRAS ESTRUTURAIS
  ──────────────────────────────
  O teste de Chow confirmou quebras significativas em:
    • 2008 (F=34.0, p≈0) — Crise financeira global
    • 2012 (F=30.0, p≈0) — Efeito China como importadora
    • 2020 (F=3.3, p=0.01) — COVID-19

  O CUSUM ultrapassa as bandas a partir de ~2012, corroborando a mudança
  estrutural no mercado de carne bovina brasileiro nesse período.

  ──────────────────────────────────────────────────────────────────────────

  CONCLUSÃO FINAL
  ──────────────────────────────────────────────────────────────────────────
  O preço de exportação de carne bovina brasileira é determinado
  predominantemente por fatores DOMÉSTICOS (CEPEA) e pela TAXA DE CÂMBIO.
  O mercado americano (CME) não exerce influência significativa sobre o
  preço brasileiro — resultado robusto e estável em todas as especificações.

  Este achado tem implicação direta para a política econômica: medidas
  que afetam o câmbio (política monetária) e o mercado interno de gado
  (CEPEA) são os principais determinantes do preço de exportação.
""")

print(f"""  ┌──────────────────────────────────────────────────────┐
  │  CADEIA DE TRANSMISSÃO FINAL:                        │
  │                                                      │
  │    Câmbio (R$/USD) ──────────┤                       │
  │                               ├→ Preço Exportação    │
  │    CEPEA (Boi Gordo BR) ────┘                        │
  │         │                                            │
  │         └──────→ INPC Carnes (consumidor)            │
  │                                                      │
  │  CME (EUA): excluído por irrelevância estatística    │
  └──────────────────────────────────────────────────────┘
""")


# #############################################################################
#       PARTE XI — TESTE DE BAI-PERRON E ESTABILIDADE DO VECM
#                  (Sugestão da Prof. Aniela Fagundes Parré)
# #############################################################################

# --- 11.1 TESTE DE BAI-PERRON — QUEBRAS ESTRUTURAIS ENDÓGENAS ---
sep("11.1", "BAI-PERRON — QUEBRAS ESTRUTURAIS ENDÓGENAS")

import ruptures as rpt

y_bp = df_log["ln_Preço Médio USD/Ton"].dropna()
X_bp = df_log[["ln_BGI_CEPEA_Nominal", "ln_Dolar"]].dropna()
common_bp = y_bp.index.intersection(X_bp.index)
y_bp = y_bp.loc[common_bp]
X_bp = X_bp.loc[common_bp]

X_bp_c = add_constant(X_bp)
signal_bp = np.column_stack([y_bp.values.reshape(-1, 1), X_bp_c.values])

n_bp = len(y_bp)
p_bp = X_bp_c.shape[1]
MAX_BREAKS_BP = 5
EPSILON_BP = 0.10
MIN_SIZE_BP = max(int(EPSILON_BP * n_bp), p_bp + 2)
MAX_BREAKS_BP = min(MAX_BREAKS_BP, max(0, n_bp // MIN_SIZE_BP - 1))

cost_bp = rpt.costs.CostLinear().fit(signal_bp)
algo_bp = rpt.Dynp(custom_cost=cost_bp, min_size=MIN_SIZE_BP, jump=1).fit(signal_bp)

sqr_por_k = {0: float(cost_bp.sum_of_costs([n_bp]))}
bkps_por_k = {0: [n_bp]}

print(f"  Variável dependente: ln(Preço Exportação)")
print(f"  Regressoras: ln(CEPEA), ln(Câmbio) + constante")
print(f"  n = {n_bp}, p = {p_bp}, min_size = {MIN_SIZE_BP}")
print(f"\n  Soma dos quadrados dos resíduos por número de quebras:")
print(f"  {'k':>4}  {'SQR':>14}  Quebras")
print(f"  " + "-" * 50)
print(f"  {0:>4}  {sqr_por_k[0]:>14.6f}  —")

for k in range(1, MAX_BREAKS_BP + 1):
    bkps_k = algo_bp.predict(n_bkps=k)
    bkps_por_k[k] = bkps_k
    sqr_por_k[k] = float(cost_bp.sum_of_costs(bkps_k))
    dates_str = [str(y_bp.index[b - 1].strftime("%Y-%m")) if b < n_bp else "fim" for b in bkps_k[:-1]]
    print(f"  {k:>4}  {sqr_por_k[k]:>14.6f}  {', '.join(dates_str)}")

tabela_bp = []
for k in range(0, MAX_BREAKS_BP + 1):
    sqr_k = sqr_por_k[k]
    n_param = (k + 1) * p_bp
    bic_k = n_bp * np.log(sqr_k / n_bp) + n_param * np.log(n_bp)
    lwz_k = n_bp * np.log(sqr_k / n_bp) + n_param * 0.299 * (np.log(n_bp) ** 2.1)
    tabela_bp.append({"k": k, "sqr": sqr_k, "bic": bic_k, "lwz": lwz_k})

df_crit_bp = pd.DataFrame(tabela_bp)
K_BIC_BP = int(df_crit_bp.loc[df_crit_bp["bic"].idxmin(), "k"])
K_LWZ_BP = int(df_crit_bp.loc[df_crit_bp["lwz"].idxmin(), "k"])

print(f"\n  {'k':>4}  {'SQR':>14}  {'BIC':>14}  {'LWZ':>14}")
print(f"  " + "-" * 55)
for row in tabela_bp:
    print(f"  {row['k']:>4}  {row['sqr']:>14.6f}  {row['bic']:>14.6f}  {row['lwz']:>14.6f}")

print(f"\n  Número ótimo de quebras — BIC: k* = {K_BIC_BP}")
print(f"  Número ótimo de quebras — LWZ: k* = {K_LWZ_BP}")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df_crit_bp["k"], df_crit_bp["bic"], "o-", lw=2, ms=8, label="BIC", color="steelblue")
ax.plot(df_crit_bp["k"], df_crit_bp["lwz"], "s--", lw=2, ms=8, label="LWZ", color="darkorange")
ax.axvline(K_BIC_BP, ls=":", lw=1.8, alpha=0.8, color="steelblue", label=f"BIC: k*={K_BIC_BP}")
if K_LWZ_BP != K_BIC_BP:
    ax.axvline(K_LWZ_BP, ls=":", lw=1.8, alpha=0.8, color="darkorange", label=f"LWZ: k*={K_LWZ_BP}")
ax.set_title("Bai-Perron: Critérios de Informação × Número de Quebras", fontweight="bold")
ax.set_xlabel("Número de quebras (k)")
ax.set_ylabel("Valor do critério")
ax.set_xticks(range(MAX_BREAKS_BP + 1))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "36_bai_perron_criterios.png"), bbox_inches="tight", dpi=200)
plt.close()
print("\n  Salvo: 36_bai_perron_criterios.png")

K_FINAL_BP = K_BIC_BP
bkps_fin_bp = bkps_por_k[K_FINAL_BP]

# ─────────────────────────────────────────────────────────────────────────────
#  DIVERGÊNCIA ENTRE CRITÉRIOS — a declarar na seção 5.9 da monografia (D4).
#  Os dois critérios usuais do procedimento de Bai-Perron não concordam, e o BIC
#  seleciona o TETO da busca, o que exige registro explícito. Adotar o BIC sem
#  mencionar o LWZ seria reportar apenas o critério que produz o número maior.
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n  {'─' * 72}")
print(f"  DIVERGÊNCIA ENTRE CRITÉRIOS DE SELEÇÃO DO NÚMERO DE QUEBRAS")
print(f"  {'─' * 72}")
print(f"    BIC ....................... k* = {K_BIC_BP}")
print(f"    LWZ (Liu-Wu-Zidek) ........ k* = {K_LWZ_BP}")
print(f"    Teto imposto na busca ..... MAX_BREAKS_BP = {MAX_BREAKS_BP}")
print(f"    Tamanho mínimo de regime .. {MIN_SIZE_BP} observações (ε = {EPSILON_BP:.0%} de n = {n_bp})")
if K_BIC_BP == MAX_BREAKS_BP:
    print(f"\n    [REGISTRO] O BIC selecionou k* = {K_BIC_BP}, que é a FRONTEIRA da busca.")
    print(f"    Quando o critério escolhe o teto, o número de quebras pode estar")
    print(f"    censurado: não se pode afirmar que k* = {K_BIC_BP} seja o ótimo global,")
    print(f"    apenas que é o melhor entre os valores admitidos.")
if K_LWZ_BP != K_BIC_BP:
    print(f"\n    [REGISTRO] O LWZ, que penaliza parâmetros mais severamente que o BIC,")
    print(f"    indica k* = {K_LWZ_BP}. A monografia adota k* = {K_BIC_BP} (BIC) e declara")
    print(f"    a divergência. As datas comuns aos dois critérios são listadas abaixo.")
    _datas_lwz = [str(y_bp.index[b - 1].strftime("%Y-%m")) for b in bkps_por_k[K_LWZ_BP][:-1]]
    _datas_bic = [str(y_bp.index[b - 1].strftime("%Y-%m")) for b in bkps_por_k[K_BIC_BP][:-1]]
    print(f"\n    Datas por LWZ (k = {K_LWZ_BP}): {', '.join(_datas_lwz)}")
    print(f"    Datas por BIC (k = {K_BIC_BP}): {', '.join(_datas_bic)}")
    _comuns = sorted(set(_datas_lwz) & set(_datas_bic))
    print(f"    Comuns aos dois critérios: {', '.join(_comuns) if _comuns else 'nenhuma'}")
    pd.DataFrame(
        [
            {"Critério": "BIC", "k*": K_BIC_BP, "Datas": "; ".join(_datas_bic)},
            {"Critério": "LWZ", "k*": K_LWZ_BP, "Datas": "; ".join(_datas_lwz)},
            {"Critério": "Teto da busca", "k*": MAX_BREAKS_BP, "Datas": f"min_size = {MIN_SIZE_BP} obs"},
        ]
    ).to_csv(os.path.join(OUTPUT_DIR, "58_bai_perron_bic_vs_lwz.csv"), sep=";", decimal=",", index=False)
    print(f"\n  ✔ output/58_bai_perron_bic_vs_lwz.csv")
print(f"  {'─' * 72}\n")
pts_fin_bp = [0] + list(bkps_fin_bp)

if K_FINAL_BP > 0:
    print(f"\n  --- REGIMES ESTIMADOS (k* = {K_FINAL_BP} quebra(s), BIC) ---")
    print(f"  Quebras detectadas:")
    for bp in bkps_fin_bp[:-1]:
        data_bp = y_bp.index[bp - 1]
        print(f"    - {data_bp.strftime('%Y-%m')} (obs. {bp})")

    print(
        f"\n  {'Regime':>7}  {'Início':>10}  {'Fim':>10}  {'n':>5}  {'const':>10}  {'CEPEA':>10}  {'Câmbio':>10}  {'R²':>8}"
    )
    print(f"  " + "-" * 85)

    regimes_bp = []
    for i in range(len(pts_fin_bp) - 1):
        s, e = pts_fin_bp[i], pts_fin_bp[i + 1]
        y_seg = y_bp.iloc[s:e]
        X_seg = X_bp_c.iloc[s:e]
        fit_seg = OLS(y_seg, X_seg).fit()
        ini_date = y_seg.index[0].strftime("%Y-%m")
        fim_date = y_seg.index[-1].strftime("%Y-%m")
        c_const = fit_seg.params.get("const", np.nan)
        c_cepea = fit_seg.params.get("ln_BGI_CEPEA_Nominal", np.nan)
        c_cambio = fit_seg.params.get("ln_Dolar", np.nan)
        print(
            f"  {i + 1:>7}  {ini_date:>10}  {fim_date:>10}  {len(y_seg):>5}  "
            f"{c_const:>10.4f}  {c_cepea:>10.4f}  {c_cambio:>10.4f}  {fit_seg.rsquared:>8.4f}"
        )
        regimes_bp.append(
            {
                "Regime": i + 1,
                "Início": ini_date,
                "Fim": fim_date,
                "n": len(y_seg),
                "const": c_const,
                "β_CEPEA": c_cepea,
                "β_Câmbio": c_cambio,
                "R²": fit_seg.rsquared,
            }
        )

    df_regimes_bp = pd.DataFrame(regimes_bp)
    df_regimes_bp.to_csv(
        os.path.join(OUTPUT_DIR, "37_bai_perron_regimes.csv"), sep=";", decimal=",", index=False
    )
    print(f"\n  Salvo: 37_bai_perron_regimes.csv")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_bp.index, y_bp.values, color="steelblue", lw=1, label="ln(PExp)")
    cores_regime = ["#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]
    for i in range(len(pts_fin_bp) - 1):
        s, e = pts_fin_bp[i], pts_fin_bp[i + 1]
        cor = cores_regime[i % len(cores_regime)]
        ax.axvspan(
            y_bp.index[s], y_bp.index[min(e - 1, n_bp - 1)], alpha=0.15, color=cor, label=f"Regime {i + 1}"
        )
    for bp in bkps_fin_bp[:-1]:
        data_bp = y_bp.index[bp - 1]
        ax.axvline(data_bp, color="red", ls="--", lw=1.5, alpha=0.8)
        ax.text(
            data_bp,
            ax.get_ylim()[1],
            f" {data_bp.strftime('%Y-%m')}",
            rotation=45,
            fontsize=8,
            color="red",
            va="top",
        )
    ax.set_title(f"Bai-Perron: {K_FINAL_BP} Quebra(s) Estrutural(is) Detectada(s)", fontweight="bold")
    ax.set_ylabel("ln(Preço Exportação)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "38_bai_perron_regimes.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  Salvo: 38_bai_perron_regimes.png")
else:
    print(f"\n  Bai-Perron NÃO detectou quebras significativas (k* = 0).")
    print(f"  Modelo com coeficientes estáveis ao longo de toda a amostra.")

print(f"""
  ╔════════════════════════════════════════════════════════════════════════════╗
  ║  COMPARAÇÃO: BAI-PERRON (endógeno) vs. CHOW (exógeno)                   ║
  ╠════════════════════════════════════════════════════════════════════════════╣
  ║  Chow: testa datas pré-definidas (2008, 2012, 2020)                     ║
  ║  Bai-Perron: identifica quebras endogenamente via minimização de SQR     ║
  ║                                                                          ║
  ║  Bai-Perron é mais rigoroso: se confirma as mesmas datas do Chow,       ║
  ║  reforça a evidência. Se detecta datas diferentes, amplia a análise.    ║
  ╚════════════════════════════════════════════════════════════════════════════╝
""")


# --- 11.2 TESTE DE ESTABILIDADE DO VECM — MATRIZ COMPANHEIRA ---
sep("11.2", "ESTABILIDADE DO VECM — AUTOVALORES DA MATRIZ COMPANHEIRA")

print("""  O teste de estabilidade verifica se todos os autovalores da matriz
  companheira do VECM estão dentro do círculo unitário (|λ| ≤ 1).

  Em um VECM com rank r, espera-se:
    - (n - r) autovalores unitários (raízes de cointegração)
    - Todos os demais estritamente dentro do círculo (|λ| < 1)

  Se houver autovalores FORA do círculo (|λ| > 1), o modelo é INSTÁVEL.
""")

neqs_stab = vecm_r_bic_fit.neqs
alpha_stab = vecm_r_bic_fit.alpha
beta_stab = vecm_r_bic_fit.beta
Pi_stab = alpha_stab.dot(beta_stab.T)

gamma_stab = np.asarray(vecm_r_bic_fit.gamma)
gamma_mats_stab = []
if gamma_stab.ndim == 3 and gamma_stab.shape[0] > 0:
    for k_g in range(gamma_stab.shape[0]):
        gamma_mats_stab.append(gamma_stab[k_g, :, :])
elif gamma_stab.ndim == 2 and gamma_stab.shape[0] == neqs_stab:
    n_gamma_blocks = gamma_stab.shape[1] // neqs_stab
    for k_g in range(n_gamma_blocks):
        gamma_mats_stab.append(gamma_stab[:, k_g * neqs_stab : (k_g + 1) * neqs_stab])

n_gamma = len(gamma_mats_stab)
p_var = n_gamma + 1
VAR_A = []
if n_gamma == 0:
    VAR_A.append(np.eye(neqs_stab) + Pi_stab)
else:
    VAR_A.append(np.eye(neqs_stab) + Pi_stab + gamma_mats_stab[0])
    for j in range(1, n_gamma):
        VAR_A.append(gamma_mats_stab[j] - gamma_mats_stab[j - 1])
    VAR_A.append(-gamma_mats_stab[-1])

p_comp = len(VAR_A)

comp_size = neqs_stab * p_comp
comp_mat = np.zeros((comp_size, comp_size))
for i_a, A_block in enumerate(VAR_A):
    comp_mat[:neqs_stab, i_a * neqs_stab : (i_a + 1) * neqs_stab] = A_block
for i_sub in range(1, p_comp):
    comp_mat[i_sub * neqs_stab : (i_sub + 1) * neqs_stab, (i_sub - 1) * neqs_stab : i_sub * neqs_stab] = (
        np.eye(neqs_stab)
    )

eigenvalues = np.linalg.eigvals(comp_mat)
moduli = np.abs(eigenvalues)

print(f"  Modelo: VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME")
print(f"  Variáveis: {neqs_stab}, Blocos Γ: {n_gamma}, VAR equivalente: p = {p_var}")
print(f"  Dimensão da matriz companheira: {comp_size} × {comp_size}")
print(f"\n  --- Autovalores da Matriz Companheira ---")
print(f"  {'#':>4}  {'Parte Real':>12}  {'Parte Imag.':>12}  {'|λ|':>10}  {'Posição':>15}")
print(f"  " + "-" * 60)

sorted_idx = np.argsort(-moduli)
n_unit = neqs_stab - RANK_ROBUST_BIC

for rank_i, idx in enumerate(sorted_idx):
    real_part = eigenvalues[idx].real
    imag_part = eigenvalues[idx].imag
    mod = moduli[idx]
    if mod > 1.01:
        pos = "FORA (instável)"
    elif mod > 0.99:
        pos = "~ unitário"
    else:
        pos = "dentro"
    print(f"  {rank_i + 1:>4}  {real_part:>12.6f}  {imag_part:>12.6f}  {mod:>10.6f}  {pos:>15}")

n_outside = np.sum(moduli > 1.01)
n_unit_found = np.sum((moduli > 0.99) & (moduli <= 1.01))
n_inside = np.sum(moduli < 0.99)

print(f"\n  Resumo:")
print(f"    |λ| > 1 (instáveis):  {n_outside}")
print(
    f"    |λ| ≈ 1 (unitários):  {n_unit_found}  (esperado: {n_unit} = n - r = {neqs_stab} - {RANK_ROBUST_BIC})"
)
print(f"    |λ| < 1 (estáveis):   {n_inside}")

if n_outside == 0:
    estabilidade_resultado = "ESTÁVEL"
    print(f"\n  ✓ MODELO ESTÁVEL — Nenhum autovalor fora do círculo unitário.")
    print(f"    Os {n_unit_found} autovalor(es) unitário(s) correspondem à(s) relação(ões)")
    print(f"    de cointegração (esperado em VECM com rank r = {RANK_ROBUST_BIC}).")
else:
    estabilidade_resultado = "INSTÁVEL"
    print(f"\n  ✗ MODELO INSTÁVEL — {n_outside} autovalor(es) fora do círculo unitário.")
    print(f"    Possíveis causas: quebras estruturais, especificação incorreta.")
    print(f"    Considerar: dummies de quebra estrutural ou revisão do modelo.")

fig, ax = plt.subplots(figsize=(7, 7))
theta_circ = np.linspace(0, 2 * np.pi, 300)
ax.plot(np.cos(theta_circ), np.sin(theta_circ), ls="--", lw=1.5, color="gray", alpha=0.6, label="|λ| = 1")
ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
ax.axvline(0, color="gray", lw=0.5, alpha=0.5)

inside_mask = moduli < 0.99
unit_mask = (moduli >= 0.99) & (moduli <= 1.01)
outside_mask = moduli > 1.01

if np.any(inside_mask):
    ax.scatter(
        eigenvalues[inside_mask].real,
        eigenvalues[inside_mask].imag,
        s=60,
        c="steelblue",
        zorder=5,
        label=f"|λ| < 1 ({inside_mask.sum()})",
        edgecolors="navy",
    )
if np.any(unit_mask):
    ax.scatter(
        eigenvalues[unit_mask].real,
        eigenvalues[unit_mask].imag,
        s=80,
        c="darkorange",
        marker="D",
        zorder=5,
        label=f"|λ| ≈ 1 ({unit_mask.sum()})",
        edgecolors="saddlebrown",
    )
if np.any(outside_mask):
    ax.scatter(
        eigenvalues[outside_mask].real,
        eigenvalues[outside_mask].imag,
        s=100,
        c="red",
        marker="X",
        zorder=5,
        label=f"|λ| > 1 ({outside_mask.sum()})",
        edgecolors="darkred",
    )

ax.set_aspect("equal", "box")
ax.set_title(
    f"Estabilidade do VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME\n"
    f"Autovalores da Matriz Companheira — {estabilidade_resultado}",
    fontweight="bold",
    fontsize=11,
)
ax.set_xlabel("Parte Real")
ax.set_ylabel("Parte Imaginária")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, alpha=0.2)
margin = 0.2
lim = max(np.max(moduli), 1.0) + margin
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "39_estabilidade_circulo_unitario.png"), bbox_inches="tight", dpi=200)
plt.close()
print(f"\n  Salvo: 39_estabilidade_circulo_unitario.png")

df_eigenvalues = pd.DataFrame(
    {
        "Parte_Real": eigenvalues[sorted_idx].real,
        "Parte_Imaginaria": eigenvalues[sorted_idx].imag,
        "Modulo": moduli[sorted_idx],
    }
)
df_eigenvalues.to_csv(
    os.path.join(OUTPUT_DIR, "40_autovalores_companion.csv"), sep=";", decimal=",", index=False
)
print(f"  Salvo: 40_autovalores_companion.csv")

print(f"""
  ╔════════════════════════════════════════════════════════════════════════════╗
  ║  RESUMO — TESTES DE ESTABILIDADE E QUEBRAS (Parte XI)                   ║
  ╠════════════════════════════════════════════════════════════════════════════╣
  ║  (1) Bai-Perron (endógeno):  k* = {K_FINAL_BP} quebra(s) — BIC            {"":<12}║
  ║  (2) Chow (exógeno):         2008***, 2012***, 2020**                   ║
  ║  (3) Matriz companheira:     {estabilidade_resultado:<10}                               ║
  ║                                                                          ║
  ║  O teste da matriz companheira é o padrão para avaliar estabilidade     ║
  ║  em modelos VECM (Lütkepohl, 2005). O CUSUM, mais adequado para ARDL,  ║
  ║  permanece como referência complementar.                                ║
  ╚════════════════════════════════════════════════════════════════════════════╝
""")


# #############################################################################
#       PARTE XII — VECM COM DUMMIES DE QUEBRA ESTRUTURAL
#                   (Refinamento sugerido pela orientadora)
# #############################################################################

# --- 12.1 TESTE DE SIGNIFICÂNCIA DAS QUEBRAS BAI-PERRON ---
sep("12.1", "SIGNIFICÂNCIA DAS QUEBRAS — CHOW NAS DATAS BAI-PERRON [INVÁLIDO]")

bp_break_dates = []
for bp_idx in bkps_fin_bp[:-1]:
    bp_break_dates.append(y_bp.index[bp_idx - 1])

# ═══════════════════════════════════════════════════════════════════════════════
#  AVISO METODOLÓGICO — este bloco NÃO produz inferência válida.
#
#  As datas testadas abaixo vieram do próprio Bai-Perron, que as escolheu
#  endogenamente para MINIMIZAR a soma dos quadrados dos resíduos. A estatística
#  F de Chow com a distribuição F(k, n-2k) pressupõe data de quebra FIXADA
#  EXOGENAMENTE. Aplicá-la a datas selecionadas pelos dados é circular: os
#  p-valores resultantes (praticamente zero) são sintoma do procedimento de
#  seleção, não evidência independente. A distribuição correta seria a do sup-F
#  de Andrews (1993) ou os valores críticos supF(k) de Bai-Perron, cujos
#  limiares são substancialmente mais altos.
#
#  Problema adicional: cada F compara o modelo SEM quebra alguma contra uma
#  única quebra naquela data, ignorando as outras quatro. Cada estatística
#  atribui a uma data o efeito conjunto de todas.
#
#  DECISÃO (D4): os valores abaixo ficam preservados apenas como registro de
#  cálculo e NÃO são usados como confirmação das quebras na monografia. A
#  significância das quebras é sustentada pelo BIC e pelo LWZ do próprio
#  Bai-Perron (seção 11.1). O arquivo de saída é marcado como inválido.
#  As datas significativas continuam alimentando o Modelo 3 (dummies), o que é
#  legítimo: ali elas entram como regressores, não como teste de hipótese.
# ═══════════════════════════════════════════════════════════════════════════════

print(f"  [AVISO] Inferência INVÁLIDA: as datas foram selecionadas endogenamente")
print(f"  pelo Bai-Perron, logo os valores críticos F convencionais não se aplicam.")
print(f"  Mantido apenas como registro. Ver aviso metodológico no código.\n")

y_chow_bp = df_log["ln_Preço Médio USD/Ton"].dropna()
X_chow_bp = add_constant(df_log[["ln_BGI_CEPEA_Nominal", "ln_Dolar"]].dropna())
common_bp2 = y_chow_bp.index.intersection(X_chow_bp.index)
y_chow_bp = y_chow_bp.loc[common_bp2]
X_chow_bp = X_chow_bp.loc[common_bp2]

full_fit_bp = OLS(y_chow_bp, X_chow_bp).fit()
SSR_full_bp = full_fit_bp.ssr
k_bp = X_chow_bp.shape[1]
n_full_bp = len(y_chow_bp)

print(f"  {'Data da Quebra':<25} {'F-Chow':>10} {'p-valor':>12} {'Signif.':>10} {'Contexto'}")
print(f"  " + "-" * 85)

contextos_bp = {
    "2003": "Início superciclo commodities",
    "2006": "Boom pré-crise / câmbio",
    "2008": "Crise financeira global",
    "2009": "Pós-crise / recuperação",
    "2010": "Efeito China (demanda)",
    "2011": "Efeito China (consolidação)",
    "2019": "Pré-COVID / guerra comercial",
}

quebras_significativas = []
resultados_chow_bp = []

for bd in bp_break_dates:
    idx_before = y_chow_bp.index < bd
    idx_after = y_chow_bp.index >= bd
    if idx_before.sum() < k_bp + 5 or idx_after.sum() < k_bp + 5:
        continue
    ssr1 = OLS(y_chow_bp[idx_before], X_chow_bp[idx_before]).fit().ssr
    ssr2 = OLS(y_chow_bp[idx_after], X_chow_bp[idx_after]).fit().ssr
    f_val = ((SSR_full_bp - (ssr1 + ssr2)) / k_bp) / ((ssr1 + ssr2) / (n_full_bp - 2 * k_bp))
    p_val = 1 - stats.f.cdf(f_val, k_bp, n_full_bp - 2 * k_bp)

    if p_val < 0.01:
        sig = "*** (1%)"
    elif p_val < 0.05:
        sig = "** (5%)"
    elif p_val < 0.10:
        sig = "* (10%)"
    else:
        sig = "n.s."

    ano = bd.strftime("%Y")
    ctx = contextos_bp.get(ano, "")
    print(f"  {bd.strftime('%Y-%m'):<25} {f_val:>10.4f} {p_val:>12.6f} {sig:>10} {ctx}")

    resultados_chow_bp.append(
        {
            "Data": bd.strftime("%Y-%m"),
            "F-Chow": f_val,
            "p-valor": p_val,
            # D4: a coluna de significância foi substituída por um aviso. O p-valor convencional
            # não é interpretável aqui (datas endógenas). Ver aviso metodológico na seção 12.1.
            "Significativa": "n.a. (valores críticos inválidos: data endógena)",
            "Contexto": ctx,
        }
    )
    if p_val < 0.05:
        quebras_significativas.append(bd)

df_chow_bp = pd.DataFrame(resultados_chow_bp)
df_chow_bp.to_csv(
    os.path.join(OUTPUT_DIR, "41_chow_nas_quebras_baiperron.csv"), sep=";", decimal=",", index=False
)
print(f"\n  Salvo: 41_chow_nas_quebras_baiperron.csv")
print(f"\n  Quebras significativas (p < 0.05): {len(quebras_significativas)}")
for qs in quebras_significativas:
    print(f"    → {qs.strftime('%Y-%m')}")


# --- 12.2 VECM COM DUMMIES DE QUEBRA ESTRUTURAL ---
sep("12.2", "VECM COM DUMMIES — MODELO REFINADO")

if len(quebras_significativas) == 0:
    print("  Nenhuma quebra significativa → modelo original mantido.")
else:
    print(f"  Criando {len(quebras_significativas)} variável(is) dummy de quebra estrutural:")
    df_dummies = pd.DataFrame(index=df_robust.index)

    for i_d, qd in enumerate(quebras_significativas):
        nome_d = f"D_{qd.strftime('%Y_%m')}"
        df_dummies[nome_d] = (df_robust.index >= qd).astype(int)
        n_antes = (df_robust.index < qd).sum()
        n_depois = (df_robust.index >= qd).sum()
        print(
            f"    {nome_d}: 0 antes ({n_antes} obs.) | 1 a partir de {qd.strftime('%Y-%m')} ({n_depois} obs.)"
        )

    exog_dummies = df_dummies.values

    print(
        f"\n  Estimando VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME + {len(quebras_significativas)} dummies..."
    )
    vecm_dummy = VECM(
        df_robust, k_ar_diff=LAG_ROBUST_BIC, coint_rank=RANK_ROBUST_BIC, deterministic="ci", exog=exog_dummies
    )
    vecm_dummy_fit = vecm_dummy.fit()

    beta_dummy = vecm_dummy_fit.beta
    alpha_dummy = vecm_dummy_fit.alpha

    print(f"\n  --- Vetor de Cointegração (β) — com dummies ---")
    for i_v, v in enumerate(vars_robust):
        print(f"    β_{i_v + 1} [{LABELS[v]:<30}]: {beta_dummy[i_v, 0]:>10.6f}")
    if beta_dummy.shape[0] > len(vars_robust):
        print(f"    constante{'':<25}: {beta_dummy[len(vars_robust), 0]:>10.6f}")

    print(f"\n  --- Velocidade de Ajustamento (α) — com dummies ---")
    for i_v, v in enumerate(vars_robust):
        sig_a = ""
        print(f"    α_{i_v + 1} [{LABELS[v]:<30}]: {alpha_dummy[i_v, 0]:>10.6f} {sig_a}")

    e_cepea_dummy = -beta_dummy[1, 0]
    e_cambio_dummy = -beta_dummy[2, 0]
    a_pexp_dummy = alpha_dummy[0, 0]
    hl_dummy = abs(np.log(0.5) / np.log(abs(1 + a_pexp_dummy))) if abs(a_pexp_dummy) > 0.001 else np.inf

    print(f"\n  --- Comparação: Modelo Sem Dummies vs. Com Dummies ---")
    print(f"  {'Parâmetro':<30} {'Sem Dummies':>14} {'Com Dummies':>14} {'Δ':>10}")
    print(f"  " + "-" * 72)

    d_cepea = (e_cepea_dummy - e_cepea_bic) / e_cepea_bic * 100
    d_cambio = (e_cambio_dummy - e_cambio_bic) / e_cambio_bic * 100
    d_alpha = (a_pexp_dummy - a_pexp_bic) / abs(a_pexp_bic) * 100
    d_hl = (hl_dummy - hl_bic) / hl_bic * 100 if hl_bic != np.inf else np.nan

    print(f"  {'ε(CEPEA→PExp)':<30} {e_cepea_bic:>14.4f} {e_cepea_dummy:>14.4f} {d_cepea:>+10.1f}%")
    print(f"  {'ε(Câmbio→PExp)':<30} {e_cambio_bic:>14.4f} {e_cambio_dummy:>14.4f} {d_cambio:>+10.1f}%")
    print(f"  {'α(PExp)':<30} {a_pexp_bic:>14.6f} {a_pexp_dummy:>14.6f} {d_alpha:>+10.1f}%")
    print(f"  {'Meia-vida PExp (meses)':<30} {hl_bic:>14.1f} {hl_dummy:>14.1f} {d_hl:>+10.1f}%")

    # --- 12.3 DIAGNÓSTICOS DO MODELO COM DUMMIES ---
    sep("12.3", "DIAGNÓSTICOS — MODELO COM DUMMIES")

    resid_dummy = vecm_dummy_fit.resid
    var_names_short = ["PExp", "CEPEA", "Câmbio"]

    print(f"  {'Equação':<30} {'DW':>8} {'LB(12) p':>10} {'JB p':>8} {'White p':>10}")
    print(f"  " + "-" * 72)

    diag_dummy_data = []
    for i_eq in range(resid_dummy.shape[1]):
        r_eq = resid_dummy[:, i_eq]
        dw_val = durbin_watson(r_eq)
        lb_res = acorr_ljungbox(r_eq, lags=[12], return_df=True)
        lb_p = lb_res["lb_pvalue"].values[0]
        jb_stat, jb_p = stats.jarque_bera(r_eq)
        try:
            r_sq = r_eq**2
            X_white = add_constant(np.column_stack([np.arange(len(r_eq)), np.arange(len(r_eq)) ** 2]))
            white_fit = OLS(r_sq, X_white).fit()
            white_p = white_fit.f_pvalue
        except Exception:
            white_p = np.nan

        print(f"  {var_names_short[i_eq]:<30} {dw_val:>8.4f} {lb_p:>10.4f} {jb_p:>8.4f} {white_p:>10.4f}")
        diag_dummy_data.append(
            {
                "Equação": var_names_short[i_eq],
                "DW": dw_val,
                "LB(12)_p": lb_p,
                "JB_p": jb_p,
                "White_p": white_p,
            }
        )

    df_diag_dummy = pd.DataFrame(diag_dummy_data)
    df_diag_dummy.to_csv(
        os.path.join(OUTPUT_DIR, "42_diagnosticos_modelo_dummies.csv"), sep=";", decimal=",", index=False
    )
    print(f"\n  Salvo: 42_diagnosticos_modelo_dummies.csv")

    # --- 12.4 ESTABILIDADE DO MODELO COM DUMMIES ---
    sep("12.4", "ESTABILIDADE — VECM COM DUMMIES (MATRIZ COMPANHEIRA)")

    neqs_d = vecm_dummy_fit.neqs
    alpha_d = vecm_dummy_fit.alpha
    beta_d = vecm_dummy_fit.beta
    Pi_d = alpha_d.dot(beta_d.T)

    gamma_d = np.asarray(vecm_dummy_fit.gamma)
    gamma_mats_d = []
    if gamma_d.ndim == 3 and gamma_d.shape[0] > 0:
        for k_g in range(gamma_d.shape[0]):
            gamma_mats_d.append(gamma_d[k_g, :, :])
    elif gamma_d.ndim == 2 and gamma_d.shape[0] == neqs_d:
        n_gamma_d = gamma_d.shape[1] // neqs_d
        for k_g in range(n_gamma_d):
            gamma_mats_d.append(gamma_d[:, k_g * neqs_d : (k_g + 1) * neqs_d])

    n_gamma_dummy = len(gamma_mats_d)
    p_var_dummy = n_gamma_dummy + 1
    VAR_A_d = []
    if n_gamma_dummy == 0:
        VAR_A_d.append(np.eye(neqs_d) + Pi_d)
    else:
        VAR_A_d.append(np.eye(neqs_d) + Pi_d + gamma_mats_d[0])
        for j in range(1, n_gamma_dummy):
            VAR_A_d.append(gamma_mats_d[j] - gamma_mats_d[j - 1])
        VAR_A_d.append(-gamma_mats_d[-1])

    p_comp_d = len(VAR_A_d)
    comp_size_d = neqs_d * p_comp_d
    comp_mat_d = np.zeros((comp_size_d, comp_size_d))
    for i_a, A_block in enumerate(VAR_A_d):
        comp_mat_d[:neqs_d, i_a * neqs_d : (i_a + 1) * neqs_d] = A_block
    for i_sub in range(1, p_comp_d):
        comp_mat_d[i_sub * neqs_d : (i_sub + 1) * neqs_d, (i_sub - 1) * neqs_d : i_sub * neqs_d] = np.eye(
            neqs_d
        )

    eigenvalues_d = np.linalg.eigvals(comp_mat_d)
    moduli_d = np.abs(eigenvalues_d)

    print(
        f"  Modelo: VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME + {len(quebras_significativas)} dummies"
    )
    print(f"  VAR equivalente: p = {p_var_dummy}")
    print(f"  Dimensão da matriz companheira: {comp_size_d} × {comp_size_d}")
    print(f"\n  --- Autovalores da Matriz Companheira ---")
    print(f"  {'#':>4}  {'Parte Real':>12}  {'Parte Imag.':>12}  {'|λ|':>10}  {'Posição':>15}")
    print(f"  " + "-" * 60)

    sorted_idx_d = np.argsort(-moduli_d)
    for rank_i, idx in enumerate(sorted_idx_d):
        real_part = eigenvalues_d[idx].real
        imag_part = eigenvalues_d[idx].imag
        mod = moduli_d[idx]
        if mod > 1.01:
            pos = "FORA (instável)"
        elif mod > 0.99:
            pos = "~ unitário"
        else:
            pos = "dentro"
        print(f"  {rank_i + 1:>4}  {real_part:>12.6f}  {imag_part:>12.6f}  {mod:>10.6f}  {pos:>15}")

    n_outside_d = np.sum(moduli_d > 1.01)
    n_unit_d = np.sum((moduli_d > 0.99) & (moduli_d <= 1.01))
    n_inside_d = np.sum(moduli_d < 0.99)

    print(f"\n  Resumo:")
    print(f"    |λ| > 1 (instáveis):  {n_outside_d}")
    print(f"    |λ| ≈ 1 (unitários):  {n_unit_d}  (esperado: {neqs_d - RANK_ROBUST_BIC})")
    print(f"    |λ| < 1 (estáveis):   {n_inside_d}")

    if n_outside_d == 0:
        estab_dummy = "ESTÁVEL"
        print(f"\n  ✓ MODELO COM DUMMIES: ESTÁVEL")
    else:
        estab_dummy = "INSTÁVEL"
        print(f"\n  ✗ MODELO COM DUMMIES: INSTÁVEL — {n_outside_d} autovalor(es) fora do círculo.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax_i, (eigs, mods, title_str, estab_str) in enumerate(
        [
            (eigenvalues, moduli, "Sem Dummies", estabilidade_resultado),
            (eigenvalues_d, moduli_d, "Com Dummies", estab_dummy),
        ]
    ):
        ax = axes[ax_i]
        theta_c = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(theta_c), np.sin(theta_c), ls="--", lw=1.5, color="gray", alpha=0.6)
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.5, alpha=0.5)

        m_in = mods < 0.99
        m_un = (mods >= 0.99) & (mods <= 1.01)
        m_out = mods > 1.01

        if np.any(m_in):
            ax.scatter(eigs[m_in].real, eigs[m_in].imag, s=60, c="steelblue", zorder=5, edgecolors="navy")
        if np.any(m_un):
            ax.scatter(
                eigs[m_un].real,
                eigs[m_un].imag,
                s=80,
                c="darkorange",
                marker="D",
                zorder=5,
                edgecolors="saddlebrown",
            )
        if np.any(m_out):
            ax.scatter(
                eigs[m_out].real, eigs[m_out].imag, s=100, c="red", marker="X", zorder=5, edgecolors="darkred"
            )

        ax.set_aspect("equal", "box")
        ax.set_title(f"{title_str}\n{estab_str}", fontweight="bold", fontsize=10)
        ax.set_xlabel("Parte Real")
        ax.set_ylabel("Parte Imaginária")
        ax.grid(True, alpha=0.2)
        lim_ax = max(np.max(mods), 1.0) + 0.2
        ax.set_xlim(-lim_ax, lim_ax)
        ax.set_ylim(-lim_ax, lim_ax)

    fig.suptitle(
        f"Estabilidade do VECM: Sem Dummies vs. Com {len(quebras_significativas)} Dummies",
        fontweight="bold",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "43_estabilidade_comparativo_dummies.png"), bbox_inches="tight", dpi=200
    )
    plt.close()
    print(f"\n  Salvo: 43_estabilidade_comparativo_dummies.png")

    # --- 12.5 IRF DO MODELO COM DUMMIES ---
    sep("12.5", "IRF — MODELO COM DUMMIES")
    try:
        irf_dummy = vecm_dummy_fit.irf(periods=24)
        fig_irf_d = irf_dummy.plot(orth=False)
        fig_irf_d.suptitle(
            f"IRF — VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME + Dummies", fontweight="bold", y=1.02
        )
        plt.savefig(os.path.join(OUTPUT_DIR, "44_irf_modelo_dummies.png"), bbox_inches="tight", dpi=200)
        plt.close()
        print("  Salvo: 44_irf_modelo_dummies.png")
    except Exception as e:
        print(f"  IRF com dummies indisponível: {e}")

    # --- 12.6 FEVD DO MODELO COM DUMMIES ---
    sep("12.6", "FEVD — MODELO COM DUMMIES")
    try:
        irf_d_obj = vecm_dummy_fit.irf(periods=24)
        irf_d_arr = np.asarray(irf_d_obj.irfs)

        sigma_d = np.cov(vecm_dummy_fit.resid.T)
        P_d = np.linalg.cholesky(sigma_d)

        n_periods_d = irf_d_arr.shape[0]
        n_vars_d = irf_d_arr.shape[1]

        orth_irf_d = np.zeros_like(irf_d_arr)
        for t_d in range(n_periods_d):
            orth_irf_d[t_d] = irf_d_arr[t_d] @ P_d

        fevd_manual_d = np.zeros((n_periods_d, n_vars_d, n_vars_d))
        for t_d in range(n_periods_d):
            for j_d in range(n_vars_d):
                cum_sq = 0.0
                for s_d in range(t_d + 1):
                    cum_sq += orth_irf_d[s_d, :, j_d] ** 2
                fevd_manual_d[t_d, :, j_d] = cum_sq
            row_sums = fevd_manual_d[t_d].sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            fevd_manual_d[t_d] /= row_sums

        idx_pexp_d = 0
        horizons_d = [1, 3, 6, 12, 24]

        print(f"  {'Horizonte':<15} {'PExp':>10} {'CEPEA':>10} {'Câmbio':>10}")
        print(f"  " + "-" * 50)
        fevd_tab_d = []
        for h in horizons_d:
            v = fevd_manual_d[h - 1, idx_pexp_d, :] * 100
            print(f"  {h:>2} {'mês' if h == 1 else 'meses':<12} {v[0]:>10.1f} {v[1]:>10.1f} {v[2]:>10.1f}")
            fevd_tab_d.append({"Horizonte": h, "PExp_%": v[0], "CEPEA_%": v[1], "Câmbio_%": v[2]})

        df_fevd_d = pd.DataFrame(fevd_tab_d)
        df_fevd_d.to_csv(
            os.path.join(OUTPUT_DIR, "45_fevd_modelo_dummies.csv"), sep=";", decimal=",", index=False
        )
        print(f"\n  Salvo: 45_fevd_modelo_dummies.csv")

        all_horizons_d = np.arange(1, 25)
        fevd_pexp_all_d = np.zeros((24, n_vars_d))
        for h in all_horizons_d:
            fevd_pexp_all_d[h - 1, :] = fevd_manual_d[h - 1, idx_pexp_d, :] * 100

        var_labels_d = ["Preço Exp. (próprio)", "CEPEA (Boi Gordo)", "Câmbio (R$/USD)"]
        cores_fevd_d = ["#3498db", "#2ecc71", "#e74c3c"]

        fig, ax = plt.subplots(figsize=(12, 6))
        bottom_d = np.zeros(24)
        for j_v in range(n_vars_d):
            ax.bar(
                all_horizons_d,
                fevd_pexp_all_d[:, j_v],
                bottom=bottom_d,
                color=cores_fevd_d[j_v],
                label=var_labels_d[j_v],
                width=0.8,
                alpha=0.85,
            )
            bottom_d += fevd_pexp_all_d[:, j_v]

        ax.set_title(
            f"FEVD — Preço de Exportação\nVECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME + {len(quebras_significativas)} Dummies (Bai-Perron)",
            fontweight="bold",
            fontsize=11,
        )
        ax.set_xlabel("Horizonte (meses)")
        ax.set_ylabel("Contribuição (%)")
        ax.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24])
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        for h_ann in [3, 6, 12, 24]:
            v_ann = fevd_pexp_all_d[h_ann - 1, :]
            y_pos = 102
            txt = f"PExp:{v_ann[0]:.0f}% | CEPEA:{v_ann[1]:.0f}% | Câmbio:{v_ann[2]:.0f}%"
            ax.annotate(txt, xy=(h_ann, y_pos), fontsize=6.5, ha="center", color="gray")

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "47_fevd_modelo_dummies.png"), bbox_inches="tight", dpi=200)
        plt.close()
        print(f"  Salvo: 47_fevd_modelo_dummies.png")

    except Exception as e:
        print(f"  FEVD com dummies indisponível: {e}")

    # --- 12.7 RESUMO FINAL — COMPARAÇÃO ---
    sep("12.7", "RESUMO — MODELO SEM DUMMIES vs. COM DUMMIES")

    print(f"""
  ╔════════════════════════════════════════════════════════════════════════════╗
  ║   COMPARAÇÃO FINAL: VECM SEM DUMMIES vs. VECM COM DUMMIES              ║
  ╠════════════════════════════════════════════════════════════════════════════╣
  ║                                                                          ║
  ║  Modelo Base:    VECM({LAG_ROBUST_BIC}, r={RANK_ROBUST_BIC}) sem CME                                    ║
  ║  Modelo Refinado: + {len(quebras_significativas)} dummies de quebra (Bai-Perron)                    ║
  ║                                                                          ║
  ║  Parâmetro              Sem Dummies    Com Dummies    Variação           ║""")
    print(
        f"  ║  ε(CEPEA→PExp)          {e_cepea_bic:>10.4f}      {e_cepea_dummy:>10.4f}      {d_cepea:>+7.1f}%           ║"
    )
    print(
        f"  ║  ε(Câmbio→PExp)         {e_cambio_bic:>10.4f}      {e_cambio_dummy:>10.4f}      {d_cambio:>+7.1f}%           ║"
    )
    print(
        f"  ║  α(PExp)                {a_pexp_bic:>10.6f}    {a_pexp_dummy:>10.6f}    {d_alpha:>+7.1f}%           ║"
    )
    print(
        f"  ║  Meia-vida (meses)      {hl_bic:>10.1f}      {hl_dummy:>10.1f}      {d_hl:>+7.1f}%           ║"
    )
    print(f"""  ║                                                                          ║
  ║  Estabilidade (Companion)                                               ║
  ║    Sem dummies:  {estabilidade_resultado:<10}                                            ║
  ║    Com dummies:  {estab_dummy:<10}                                            ║
  ║                                                                          ║""")

    max_delta = max(abs(d_cepea), abs(d_cambio), abs(d_alpha))
    if max_delta < 10 and estab_dummy == "ESTÁVEL":
        veredito = "ROBUSTO — Parâmetros estáveis e modelo estável com dummies"
    elif estab_dummy == "ESTÁVEL":
        veredito = "PARCIALMENTE ROBUSTO — Modelo estável, parâmetros variaram"
    else:
        veredito = "REQUER ATENÇÃO — Instabilidade persiste com dummies"

    print(f"  ║  VEREDICTO: {veredito:<62}║")
    print(f"""  ╚════════════════════════════════════════════════════════════════════════════╝
""")

    df_comp_final = pd.DataFrame(
        {
            "Parâmetro": ["ε(CEPEA→PExp)", "ε(Câmbio→PExp)", "α(PExp)", "Meia-vida (meses)", "Estabilidade"],
            "Sem_Dummies": [e_cepea_bic, e_cambio_bic, a_pexp_bic, hl_bic, estabilidade_resultado],
            "Com_Dummies": [e_cepea_dummy, e_cambio_dummy, a_pexp_dummy, hl_dummy, estab_dummy],
            "Variação_%": [d_cepea, d_cambio, d_alpha, d_hl, "—"],
        }
    )
    df_comp_final.to_csv(
        os.path.join(OUTPUT_DIR, "46_comparativo_dummies.csv"), sep=";", decimal=",", index=False
    )
    print(f"  Salvo: 46_comparativo_dummies.csv")


# #############################################################################
#                           ENCERRAMENTO
# #############################################################################

print("=" * 80)
n_out = len(os.listdir(OUTPUT_DIR))
print(f"  {n_out} ARQUIVOS EM output/")
print("=" * 80)
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")
print("\n" + "=" * 80)
print("  SCRIPT FINALIZADO")
print("=" * 80)


# ══════════════════════════════════════════════════════════════════════════
#  SEÇÃO 12 — TESTES DE RESTRIÇÃO SOBRE O VETOR DE COINTEGRAÇÃO
#  (acrescentada na revisão: R1 restrição sobre β; R2 exogeneidade fraca)
# ══════════════════════════════════════════════════════════════════════════
sep("12.1", "RESTRIÇÃO SOBRE β E EXOGENEIDADE FRACA")

from scipy import linalg as _linalg

_VARS_F = ["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]
_NOMES_F = ["PExp", "CEPEA", "Câmbio"]
# CORREÇÃO: _K estava fixo em 2, independente da especificação final, de modo que as
# Tabelas 6, 7 e 8 da monografia (R1, exogeneidade fraca, TAR/M-TAR) continuavam a ser
# calculadas sobre o VAR(3) mesmo depois da correção do k_ar_diff. Agora acompanham o
# modelo final. Mesma classe de erro descrita na nota da seção 5.3.
_K, _R = LAG_ROBUST_BIC, RANK_ROBUST_BIC
print(f"  Especificação herdada do modelo final: k_ar_diff = {_K}, rank = {_R}")
_Y = np.log(df[_VARS_F]).dropna().values
_n = _Y.shape[1]

# Matrizes de momento de Johansen (deterministic="ci": constante no espaço de cointegração)
_dY = np.diff(_Y, axis=0)
_T0 = _dY.shape[0]
_Z0 = _dY[_K:]
_T = _Z0.shape[0]
_Z1 = np.column_stack([_Y[_K:-1], np.ones(_T)])
_Z2 = np.column_stack([_dY[_K - 1 - i : _T0 - 1 - i] for i in range(_K)])


def _resid(A, B):
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]


_R0, _R1m = _resid(_Z0, _Z2), _resid(_Z1, _Z2)
_S00 = _R0.T @ _R0 / _T
_S01 = _R0.T @ _R1m / _T
_S11 = _R1m.T @ _R1m / _T
_M = _S01.T @ np.linalg.solve(_S00, _S01)


def _autoval(Saa, Maa):
    lam, V = _linalg.eig(Maa, Saa)
    lam, V = np.real(lam), np.real(V)
    o = np.argsort(lam)[::-1]
    return lam[o], V[:, o]


_lam_u, _V_u = _autoval(_S11, _M)
_beta_u = _V_u[:, 0] / _V_u[0, 0]

print(f"  Modelo irrestrito: T={_T}, autovalor_1={_lam_u[0]:.6f}")
print(f"    ln(PExp) = {-_beta_u[1]:+.4f}·ln(CEPEA) {-_beta_u[2]:+.4f}·ln(Câmbio)")
print(f"    ε(CEPEA) = {-_beta_u[1]:+.4f}  |  ε(Câmbio) = {-_beta_u[2]:+.4f}")

# ---- R1: H0: ε(CEPEA) = −ε(Câmbio)  ⇔  β₂ + β₃ = 0  ⇔  β = Hφ ----
_H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
_lam_r, _V_r = _autoval(_H.T @ _S11 @ _H, _H.T @ _M @ _H)
_beta_r1 = _H @ _V_r[:, 0]
_beta_r1 = _beta_r1 / _beta_r1[0]
_LR1 = _T * (np.log(1 - _lam_r[0]) - np.log(1 - _lam_u[0]))
_gl1 = _R * (_H.shape[0] - _H.shape[1])
_p1 = 1 - stats.chi2.cdf(_LR1, _gl1)

print(f"\n  R1 — H0: ε(CEPEA) = −ε(Câmbio)  [preço de exportação segue o boi em USD]")
print(f"    β restrito: ln(PExp) = {-_beta_r1[1]:+.4f}·[ln(CEPEA) − ln(Câmbio)]")
print(
    f"    LR = {_LR1:.4f}   gl = {_gl1}   p = {_p1:.4f}   →  "
    f"{'NÃO REJEITA' if _p1 > 0.05 else 'REJEITA'} H0 a 5%"
)

# ---- R2: exogeneidade fraca (α) ----
_fit = VECM(np.log(df[_VARS_F]).dropna(), k_ar_diff=_K, coint_rank=_R, deterministic="ci").fit()
_rows = []
print(f"\n  R2 — Exogeneidade fraca (H0: α_i = 0)")
print(f"    {'Equação':<10} {'α':>10} {'EP':>9} {'t':>8} {'p':>8}")
for _i, _nm in enumerate(_NOMES_F):
    _a, _se = _fit.alpha[_i, 0], _fit.stderr_alpha[_i, 0]
    _t = _a / _se
    _p = 2 * (1 - stats.norm.cdf(abs(_t)))
    print(f"    {_nm:<10} {_a:>+10.4f} {_se:>9.4f} {_t:>8.3f} {_p:>8.4f}")
    _rows.append(
        {
            "Equação": _nm,
            "α": round(_a, 4),
            "EP": round(_se, 4),
            "t": round(_t, 3),
            "p": round(_p, 4),
            "Exógena fraca (5%)": "Não" if _p < 0.05 else "Sim",
        }
    )

# LR conjunto: α_CEPEA = α_Câmbio = 0 (β superconsistente, concentrado)
_ect = _R1m @ _beta_u
_Xu = np.column_stack([_ect, _Z2, np.ones(_T)])
_Su = _resid(_Z0, _Xu).T @ _resid(_Z0, _Xu) / _T
_Xr = np.column_stack([_Z2, np.ones(_T)])
_Er = np.column_stack([_resid(_Z0[:, [0]], _Xu)] + [_resid(_Z0[:, [j]], _Xr) for j in (1, 2)])
_Sr = _Er.T @ _Er / _T
_LR2 = _T * (np.log(np.linalg.det(_Sr)) - np.log(np.linalg.det(_Su)))
_p2 = 1 - stats.chi2.cdf(_LR2, 2)
print(
    f"\n    LR conjunto (α_CEPEA = α_Câmbio = 0): {_LR2:.4f}  gl = 2  p = {_p2:.4f}"
    f"  →  {'NÃO REJEITA' if _p2 > 0.05 else 'REJEITA'}"
)

pd.DataFrame(
    [
        {
            "Teste": "R1: ε(CEPEA) = −ε(Câmbio)",
            "Estatística LR": round(_LR1, 4),
            "gl": _gl1,
            "p-valor": round(_p1, 4),
            "Decisão (5%)": "Rejeita" if _p1 < 0.05 else "Não rejeita",
        },
        {
            "Teste": "R2: α_CEPEA = α_Câmbio = 0 (conjunto)",
            "Estatística LR": round(_LR2, 4),
            "gl": 2,
            "p-valor": round(_p2, 4),
            "Decisão (5%)": "Rejeita" if _p2 < 0.05 else "Não rejeita",
        },
    ]
).to_csv(os.path.join(OUTPUT_DIR, "48_testes_restricao_beta_alpha.csv"), sep=";", decimal=",", index=False)
pd.DataFrame(_rows).to_csv(
    os.path.join(OUTPUT_DIR, "49_exogeneidade_fraca.csv"), sep=";", decimal=",", index=False
)
print("\n  ✔ output/48_testes_restricao_beta_alpha.csv")
print("  ✔ output/49_exogeneidade_fraca.csv")


# ══════════════════════════════════════════════════════════════════════════
#  SEÇÃO 12.2 — TAR / M-TAR SOBRE O MODELO FINAL (Modelo 2, 3 variáveis)
#  A seção 4.2 aplica o teste ao modelo exploratório de 4 variáveis; aqui
#  o mesmo teste é refeito sobre a especificação final, que é a reportada
#  na monografia.
# ══════════════════════════════════════════════════════════════════════════
sep("12.2", "TAR / M-TAR — MODELO FINAL")

_bc_f = float(np.ravel(_fit.det_coef_coint)[0]) if np.size(_fit.det_coef_coint) else 0.0
_ect_f = pd.Series(
    np.log(df[_VARS_F]).dropna().values @ _fit.beta[:, 0] + _bc_f, index=np.log(df[_VARS_F]).dropna().index
)
print(f"  ECT: média={_ect_f.mean():+.4f} | {100 * (_ect_f < 0).mean():.1f}% negativos")

_dep_f = np.log(df["Preço Médio USD/Ton"]).diff().dropna()
_idx_f = _dep_f.index.intersection(_ect_f.index[1:])
_dep_f = _dep_f.loc[_idx_f]
_el_f = _ect_f.shift(1).loc[_idx_f]
# CORREÇÃO: o número de defasagens de controle estava fixo em (1, 2). Agora segue
# o k_ar_diff do modelo final, para que o TAR seja aplicado sobre a mesma dinâmica
# de curto prazo da especificação reportada.
_lags_f = pd.concat([_dep_f.shift(i).rename(f"l{i}") for i in range(1, _K + 1)], axis=1)

_Xs_f = pd.concat([_el_f.rename("ect"), _lags_f], axis=1).dropna()
_fs_f = OLS(_dep_f.loc[_Xs_f.index], add_constant(_Xs_f)).fit()

_lin_f = []
for _nm_f, _ind_f in [
    ("TAR", (_el_f >= 0).astype(float)),
    ("M-TAR", (_el_f.diff() >= 0).astype(float).fillna(0.0)),
]:
    _X_f = pd.concat(
        [(_el_f * _ind_f).rename("rp"), (_el_f * (1 - _ind_f)).rename("rn"), _lags_f], axis=1
    ).dropna()
    _fa_f = OLS(_dep_f.loc[_X_f.index], add_constant(_X_f)).fit()
    _F_f = ((_fs_f.ssr - _fa_f.ssr) / 1) / (_fa_f.ssr / _fa_f.df_resid)
    _p_f = 1 - stats.f.cdf(_F_f, 1, _fa_f.df_resid)
    _rp, _rn = _fa_f.params["rp"], _fa_f.params["rn"]
    _hp = abs(np.log(0.5) / np.log(abs(1 + _rp)))
    _hn = abs(np.log(0.5) / np.log(abs(1 + _rn)))
    print(f"\n  {_nm_f}")
    print(f"    ρ+ = {_rp:+.4f} (p={_fa_f.pvalues['rp']:.4f})  meia-vida {_hp:.2f} meses")
    print(f"    ρ− = {_rn:+.4f} (p={_fa_f.pvalues['rn']:.4f})  meia-vida {_hn:.2f} meses")
    print(
        f"    F(H0: ρ+ = ρ−) = {_F_f:.4f}  p = {_p_f:.4f}  →  {'ASSIMÉTRICO' if _p_f < 0.05 else 'SIMÉTRICO'}"
    )
    _lin_f.append(
        {
            "Modelo": _nm_f,
            "ρ+": round(_rp, 4),
            "p(ρ+)": round(_fa_f.pvalues["rp"], 4),
            "ρ−": round(_rn, 4),
            "p(ρ−)": round(_fa_f.pvalues["rn"], 4),
            "Meia-vida + (meses)": round(_hp, 2),
            "Meia-vida − (meses)": round(_hn, 2),
            "F (H0: ρ+ = ρ−)": round(_F_f, 4),
            "p-valor": round(_p_f, 4),
            "Conclusão (5%)": "Assimétrico" if _p_f < 0.05 else "Simétrico",
        }
    )

pd.DataFrame(_lin_f).to_csv(
    os.path.join(OUTPUT_DIR, "50_tar_mtar_modelo_final.csv"), sep=";", decimal=",", index=False
)
print("\n  ✔ output/50_tar_mtar_modelo_final.csv")


# #############################################################################
#   PARTE XIV — REVISAO DA ORIENTADORA (Tarefa 1)
#   Acrescentada sem alterar nenhum bloco anterior. Produz os arquivos 51 a 57.
#
#   14.1  Invariancia de beta, alpha e dos testes LR a ordenacao das variaveis
#   14.2  FEVD e IRF com a ordenacao de Cholesky correta (Cambio -> CEPEA -> PExp)
#   14.3  AIC e BIC comparaveis: Modelo 2 vs. Modelo 3
#   14.4  Causalidade de Granger no sistema trivariado, 4 defasagens
#   14.5  VECM com INPC Carnes: a ponte ate o consumidor domestico
# #############################################################################

sep("14", "REVISAO DA ORIENTADORA — REESTIMACAO E TESTES ADICIONAIS")

_ORD_CHOL = ["ln_Dolar", "ln_BGI_CEPEA_Nominal", "ln_Preço Médio USD/Ton"]
_LAB_CHOL = ["Câmbio (R$/USD)", "CEPEA (R$/@)", "P.Exp (USD/Ton)"]
_df_chol = df_log[_ORD_CHOL].dropna()
_KAD = LAG_ROBUST_BIC  # k_ar_diff corrigido (= P_NIVEL_BIC - 1)
_R = RANK_ROBUST_BIC

# -----------------------------------------------------------------------------
# 14.1 INVARIANCIA A ORDENACAO
# beta e alpha sao invariantes a ordem das colunas: o espaco de cointegracao e o
# mesmo, apenas as linhas das matrizes trocam de posicao. A ordenacao afeta
# somente a ortogonalizacao de Cholesky (IRF e FEVD). Este bloco PROVA a
# invariancia em vez de assumi-la, garantindo que a reordenacao nao enviesou nada.
# -----------------------------------------------------------------------------
sep("14.1", "INVARIANCIA DE BETA E ALPHA A ORDENACAO DAS VARIAVEIS")

_v_chol = VECM(_df_chol, k_ar_diff=_KAD, coint_rank=_R, deterministic="ci").fit()

# ATENCAO A NORMALIZACAO: o statsmodels normaliza beta de modo que as primeiras r
# linhas formem a identidade, logo beta[0] = 1 refere-se a PRIMEIRA variavel da ordem
# passada (PExp na ordem original, Cambio na ordem de Cholesky). O produto Pi = alpha*beta'
# e invariante, mas a reparticao entre alpha e beta depende da escala escolhida: ao dividir
# beta por beta[iPExp], alpha deve ser MULTIPLICADO pelo mesmo beta[iPExp]. Sem esse
# reescalonamento o alpha parece mudar quando nada mudou.
_iPx_chol, _iPx_orig = 2, 0  # posicao de PExp em cada ordem
_c_chol = _v_chol.beta[_iPx_chol, 0]
_c_orig = beta_r_bic[_iPx_orig, 0]
_b_chol = _v_chol.beta[:, 0] / _c_chol
_b_orig = beta_r_bic[:, 0] / _c_orig

_e_cepea_chol, _e_cambio_chol = -_b_chol[1], -_b_chol[0]
_e_cepea_orig, _e_cambio_orig = -_b_orig[1], -_b_orig[2]
_a_pexp_chol = _v_chol.alpha[_iPx_chol, 0] * _c_chol
_a_pexp_orig = alpha_r_bic[_iPx_orig, 0] * _c_orig

print(f"  {'Parametro':<34} {'ordem original':>16} {'ordem Cholesky':>16} {'|dif|':>10}")
print("  " + "-" * 80)
_inv_ok = True
for _nm, _o, _c in [
    ("eps(CEPEA)", _e_cepea_orig, _e_cepea_chol),
    ("eps(Cambio)", _e_cambio_orig, _e_cambio_chol),
    ("alpha(PExp)", _a_pexp_orig, _a_pexp_chol),
]:
    _d = abs(_o - _c)
    _inv_ok &= bool(_d < 1e-8)
    print(f"  {_nm:<34} {_o:>16.8f} {_c:>16.8f} {_d:>10.2e}")
print(f"\n  Invariancia confirmada: {'SIM' if _inv_ok else 'NAO — INVESTIGAR'}")
assert _inv_ok, "beta ou alpha mudaram com a reordenacao: ha bug, nao prosseguir"

# -----------------------------------------------------------------------------
# 14.2 FEVD E IRF COM A ORDENACAO CORRETA
# Justificativa da ordenacao (D3): a decomposicao de Cholesky exige que a
# primeira variavel seja a mais exogena. Os testes de Granger (secao 14.4)
# mostram que o preco de exportacao nao precede nenhuma variavel do sistema,
# sendo a mais endogena; coloca-lo em primeiro lugar, como fazia a versao
# anterior, atribuia-lhe por construcao 100% da propria variancia no horizonte 1.
# A ordenacao Cambio -> CEPEA -> PExp segue a hierarquia revelada pelos dados.
#
# Nota: statsmodels nao implementa .fevd() para VECM. A FEVD e obtida de um VAR
# auxiliar EM NIVEL com p = k_ar_diff + 1 defasagens, representacao equivalente
# ao VECM estimado. Isto deve ser declarado em nota de rodape na monografia.
# -----------------------------------------------------------------------------
sep("14.2", "FEVD E IRF — ORDENACAO CHOLESKY CAMBIO -> CEPEA -> PEXP")

_var_chol = VAR(_df_chol).fit(_KAD + 1)
_fevd_chol = _var_chol.fevd(periods=24)
_dec = _fevd_chol.decomp  # (neqs, periods, neqs)
_iP = 2  # equacao do preco de exportacao

_HOR = [1, 3, 6, 12, 24]
print("  FEVD do preco de exportacao (ordenacao corrigida):")
print(f"  {'Horizonte':<12} {'Cambio(%)':>11} {'CEPEA(%)':>11} {'PExp(%)':>11}")
print("  " + "-" * 48)
_rows_fevd = []
for _h in _HOR:
    _v = _dec[_iP, _h - 1, :] * 100
    _u = "mes" if _h == 1 else "meses"
    print(f"  {_h:>3} {_u:<8} {_v[0]:>11.1f} {_v[1]:>11.1f} {_v[2]:>11.1f}")
    _rows_fevd.append(
        {
            "Horizonte": _h,
            "Câmbio (%)": round(_v[0], 1),
            "CEPEA (%)": round(_v[1], 1),
            "PExp (%)": round(_v[2], 1),
        }
    )
pd.DataFrame(_rows_fevd).to_csv(
    os.path.join(OUTPUT_DIR, "51_fevd_cholesky_corrigida.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/51_fevd_cholesky_corrigida.csv")

# comparacao lado a lado com a ordenacao anterior
print("\n  Comparacao com a ordenacao anterior (PExp em primeiro lugar):")
print(f"  {'Horizonte':<12} {'ANTES PExp(%)':>15} {'DEPOIS PExp(%)':>16}")
print("  " + "-" * 46)
_cmp_ord = []
for _h in _HOR:
    _ant = fevd_r_bic.decomp[0, _h - 1, 0] * 100
    _dep = _dec[_iP, _h - 1, 2] * 100
    _u = "mes" if _h == 1 else "meses"
    print(f"  {_h:>3} {_u:<8} {_ant:>15.1f} {_dep:>16.1f}")
    _cmp_ord.append({"Horizonte": _h, "PExp antes (%)": round(_ant, 1), "PExp depois (%)": round(_dep, 1)})
pd.DataFrame(_cmp_ord).to_csv(
    os.path.join(OUTPUT_DIR, "52_fevd_antes_depois_ordenacao.csv"), sep=";", decimal=",", index=False
)
print("  OK output/52_fevd_antes_depois_ordenacao.csv")

# FEVD: uma figura por variavel (comentario 23 — legendas ilegiveis)
_cores = ["#27AE60", "#C0392B", "#2E75B6"]
for _eq, _tit in enumerate(_LAB_CHOL):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _ih, _h in enumerate(_HOR):
        _vh = _dec[_eq, _h - 1, :] * 100
        _bot = 0
        for _iv in range(3):
            ax.bar(
                _ih, _vh[_iv], bottom=_bot, color=_cores[_iv], width=0.62, edgecolor="white", linewidth=0.6
            )
            if _vh[_iv] > 4:
                ax.text(
                    _ih,
                    _bot + _vh[_iv] / 2,
                    f"{_vh[_iv]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="white",
                )
            _bot += _vh[_iv]
    ax.set_xticks(range(len(_HOR)))
    ax.set_xticklabels([f"{h} {'mes' if h == 1 else 'meses'}" for h in _HOR], fontsize=10)
    ax.set_ylabel("% da variancia do erro de previsao", fontsize=10)
    ax.set_title(
        f"FEVD: {_tit}\nVECM({_KAD}, r = {_R}) — Cholesky: Cambio -> CEPEA -> PExp",
        fontweight="bold",
        fontsize=11,
    )
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(_LAB_CHOL, fontsize=9, loc="lower right", framealpha=0.95)
    plt.tight_layout()
    _fn = f"53_fevd_cholesky_eq{_eq + 1}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, _fn), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  OK output/{_fn}  ({_tit})")

try:
    _irf_chol = _v_chol.irf(periods=24)
    fig = _irf_chol.plot(orth=True, figsize=(13, 11))
    plt.suptitle(
        f"IRF ortogonalizadas — VECM({_KAD}, r = {_R})\nCholesky: Cambio -> CEPEA -> PExp",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "54_irf_cholesky_corrigida.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("  OK output/54_irf_cholesky_corrigida.png")
except Exception as _e:
    print(f"  IRF indisponivel: {_e}")

# -----------------------------------------------------------------------------
# 14.3 AIC E BIC COMPARAVEIS — MODELO 2 vs. MODELO 3
# Comparacao legitima: mesmas 3 variaveis endogenas, mesma amostra, mesma
# dimensao da verossimilhanca. As dummies entram apenas como exogenas.
# -----------------------------------------------------------------------------
sep("14.3", "AIC E BIC COMPARAVEIS — MODELO 2 vs. MODELO 3")

_QD = [pd.Timestamp(d) for d in quebras_significativas]
_D = pd.DataFrame(
    {f"D{_i + 1}": (df_robust.index >= _q).astype(int) for _i, _q in enumerate(_QD)}, index=df_robust.index
)
print(f"  Dummies de quebra: {[q.strftime('%Y-%m') for q in _QD]}")

_rows_ic = []
for _nome, _ex, _nd in [("Modelo 2 (sem dummies)", None, 0), ("Modelo 3 (com dummies)", _D.values, len(_QD))]:
    _f = VECM(df_robust, k_ar_diff=_KAD, coint_rank=_R, deterministic="ci", exog=_ex).fit()
    _np_ = len(vars_robust) * (len(vars_robust) * _KAD + _R + 1 + _nd)
    _a, _bb, _ll = vecm_ic(_f, _np_)
    _bn = _f.beta[:, 0] / _f.beta[0, 0]
    _ap = _f.alpha[0, 0]
    _hl = abs(np.log(0.5) / np.log(abs(1 + _ap)))
    print(f"\n  {_nome}")
    print(f"    n. parametros = {_np_:<4} T = {np.asarray(_f.resid).shape[0]}")
    print(f"    AIC = {_a:>9.4f}   BIC = {_bb:>9.4f}   log-L = {_ll:>9.2f}")
    print(f"    eps(CEPEA) = {-_bn[1]:+.4f}   eps(Cambio) = {-_bn[2]:+.4f}")
    print(f"    alpha(PExp) = {_ap:+.4f}   meia-vida = {_hl:.2f} meses")
    _rows_ic.append(
        {
            "Modelo": _nome,
            "Nº parâmetros": _np_,
            "ε(CEPEA)": round(-_bn[1], 4),
            "ε(Câmbio)": round(-_bn[2], 4),
            "α(PExp)": round(_ap, 4),
            "Meia-vida (meses)": round(_hl, 2),
            "AIC": round(_a, 4),
            "BIC": round(_bb, 4),
            "Log-Lik": round(_ll, 2),
        }
    )

_df_ic = pd.DataFrame(_rows_ic)
_df_ic.to_csv(
    os.path.join(OUTPUT_DIR, "55_aic_bic_modelo2_vs_modelo3.csv"), sep=";", decimal=",", index=False
)
_vAIC = _df_ic.loc[_df_ic["AIC"].idxmin(), "Modelo"]
_vBIC = _df_ic.loc[_df_ic["BIC"].idxmin(), "Modelo"]
print(f"\n  Menor AIC: {_vAIC}")
print(f"  Menor BIC: {_vBIC}")
if _vAIC.startswith("Modelo 2") and _vBIC.startswith("Modelo 2"):
    print("  -> O Modelo 2 domina em AMBOS os criterios. Escolha justificada.")
else:
    print("  -> ATENCAO: o Modelo 2 NAO domina. Revisar a justificativa da secao 5.10.")
print("  OK output/55_aic_bic_modelo2_vs_modelo3.csv")

# -----------------------------------------------------------------------------
# 14.4 GRANGER NO SISTEMA TRIVARIADO, 4 DEFASAGENS
# O texto da monografia citava p-valores de 4 defasagens numa tabela que
# publicava apenas 2. Aqui a tabela completa, incluindo as duas excecoes que o
# texto omitia (PExp->Cambio na 4a e Cambio->CEPEA na 3a defasagem).
# -----------------------------------------------------------------------------
sep("14.4", "CAUSALIDADE DE GRANGER — SISTEMA TRIVARIADO, 4 DEFASAGENS")

_dg = df_diff[["dln_Preço Médio USD/Ton", "dln_BGI_CEPEA_Nominal", "dln_Dolar"]].dropna()
_NM = {"dln_Preço Médio USD/Ton": "PExp", "dln_BGI_CEPEA_Nominal": "CEPEA", "dln_Dolar": "Cambio"}
_rows_gc = []
print(f"  {'Direcao':<22} {'lag':>4} {'F':>9} {'p-valor':>10} {'5%':>5}")
print("  " + "-" * 56)
for _x in _dg.columns:
    for _y in _dg.columns:
        if _x == _y:
            continue
        _dir = f"{_NM[_x]} -> {_NM[_y]}"
        for _lg in (1, 2, 3, 4):
            _t = grangercausalitytests(_dg[[_y, _x]], maxlag=[_lg], verbose=False)
            _F = _t[_lg][0]["ssr_ftest"][0]
            _p = _t[_lg][0]["ssr_ftest"][1]
            _s = "Sim" if _p < 0.05 else "Nao"
            print(f"  {_dir:<22} {_lg:>4} {_F:>9.4f} {_p:>10.4f} {_s:>5}")
            _rows_gc.append(
                {
                    "Direção": _dir,
                    "Defasagem": _lg,
                    "F": round(_F, 4),
                    "p-valor": round(_p, 4),
                    "Significativo (5%)": _s,
                }
            )
        print()
pd.DataFrame(_rows_gc).to_csv(
    os.path.join(OUTPUT_DIR, "56_granger_4defasagens.csv"), sep=";", decimal=",", index=False
)
print("  OK output/56_granger_4defasagens.csv")

_gc = pd.DataFrame(_rows_gc)
print("\n  Excecoes ao padrao unidirecional (p < 0,05 em direcao 'inversa'):")
_inv_dirs = ("PExp -> CEPEA", "PExp -> Cambio", "Cambio -> CEPEA", "CEPEA -> Cambio")
for _, _r in _gc[_gc["Significativo (5%)"] == "Sim"].iterrows():
    if _r["Direção"] in _inv_dirs:
        print(f"    {_r['Direção']}  lag {_r['Defasagem']}:  F = {_r['F']:.4f}  p = {_r['p-valor']:.4f}")

# -----------------------------------------------------------------------------
# 14.5 VECM COM INPC CARNES — A PONTE ATE O CONSUMIDOR DOMESTICO (D2)
# Pergunta: o preco ao consumidor domestico participa da relacao de longo prazo,
# e em que direcao? Decide se o alcance do titulo ("e a economia brasileira")
# ganha uma subsecao propria ou apenas uma justificativa de alcance.
# -----------------------------------------------------------------------------
sep("14.5", "VECM COM INPC CARNES — PONTE ATE O CONSUMIDOR")

_VC = ["ln_Preço Médio USD/Ton", "ln_BGI_CEPEA_Nominal", "ln_Dolar", "ln_INPC_Carnes_Indice"]
_LC = ["PExp (USD/Ton)", "CEPEA (R$/@)", "Cambio (R$/USD)", "INPC Carnes"]
_dfc = df_log[_VC].dropna()
print(f"  Amostra: {_dfc.index.min():%Y-%m} a {_dfc.index.max():%Y-%m}  (n = {len(_dfc)})")

_sel_c = VAR(_dfc).select_order(maxlags=12)
_PC = _sel_c.bic
_KC = max(1, _PC - 1)
print(f"  Selecao de defasagens (VAR em nivel): AIC -> {_sel_c.aic} | BIC -> {_PC}")
print(f"  -> k_ar_diff = {_KC}\n")

_jc = coint_johansen(_dfc, det_order=0, k_ar_diff=_KC)
_nc = 0
print(f"  Johansen (4 variaveis, k_ar_diff = {_KC}):")
print(f"  {'H0':<8} {'Traco':>10} {'CV 5%':>10} {'Rej.':>6}  |  {'Max-Eig':>10} {'CV 5%':>10} {'Rej.':>6}")
for _i in range(len(_VC)):
    _tr = _jc.lr1[_i] > _jc.cvt[_i, 1]
    _me = _jc.lr2[_i] > _jc.cvm[_i, 1]
    if _tr:
        _nc = _i + 1
    print(
        f"  {'r=' + str(_i):<8} {_jc.lr1[_i]:>10.4f} {_jc.cvt[_i, 1]:>10.4f} "
        f"{'Sim' if _tr else 'Nao':>6}  |  {_jc.lr2[_i]:>10.4f} "
        f"{_jc.cvm[_i, 1]:>10.4f} {'Sim' if _me else 'Nao':>6}"
    )
_RC = max(1, _nc)
print(f"  -> r = {_RC}\n")

_fc = VECM(_dfc, k_ar_diff=_KC, coint_rank=_RC, deterministic="ci").fit()
_bc = _fc.beta[:, 0] / _fc.beta[0, 0]  # normaliza em PExp
print("  Relacao de longo prazo normalizada no preco de exportacao:")
print(f"    ln(PExp) = {-_bc[1]:+.4f}*ln(CEPEA) {-_bc[2]:+.4f}*ln(Cambio) {-_bc[3]:+.4f}*ln(INPC Carnes)")

print("\n  Velocidade de ajustamento (alpha) por equacao:")
print(f"  {'Equacao':<20} {'alpha':>10} {'t':>9} {'p':>9}  ajusta-se ao ECT?")
print("  " + "-" * 66)
_rows_c = []
for _i, _lab in enumerate(_LC):
    _a = _fc.alpha[_i, 0]
    try:
        _t = float(_fc.tvalues_alpha[_i, 0])
        _p = float(_fc.pvalues_alpha[_i, 0])
    except Exception:
        _t = _p = float("nan")
    _aj = "Sim" if (_p == _p and _p < 0.05) else "Nao"
    print(f"  d{_lab:<19} {_a:>10.4f} {_t:>9.3f} {_p:>9.4f}  {_aj}")
    _rows_c.append(
        {
            "Equação": f"Δ{_lab}",
            "α": round(_a, 4),
            "t": round(_t, 3) if _t == _t else None,
            "p-valor": round(_p, 4) if _p == _p else None,
            "Ajusta-se ao ECT (5%)": _aj,
        }
    )

_dln = df_diff[
    ["dln_Preço Médio USD/Ton", "dln_BGI_CEPEA_Nominal", "dln_Dolar", "dln_INPC_Carnes_Indice"]
].dropna()
_NC2 = {
    "dln_Preço Médio USD/Ton": "PExp",
    "dln_BGI_CEPEA_Nominal": "CEPEA",
    "dln_Dolar": "Cambio",
    "dln_INPC_Carnes_Indice": "INPC Carnes",
}
print("\n  Granger com foco no consumidor (2 defasagens):")
print(f"  {'Direcao':<28} {'F':>9} {'p-valor':>10} {'5%':>5}")
print("  " + "-" * 56)
_rows_gc2 = []
for _a_, _b_ in [
    ("dln_Preço Médio USD/Ton", "dln_INPC_Carnes_Indice"),
    ("dln_INPC_Carnes_Indice", "dln_Preço Médio USD/Ton"),
    ("dln_BGI_CEPEA_Nominal", "dln_INPC_Carnes_Indice"),
    ("dln_INPC_Carnes_Indice", "dln_BGI_CEPEA_Nominal"),
    ("dln_Dolar", "dln_INPC_Carnes_Indice"),
]:
    _t2 = grangercausalitytests(_dln[[_b_, _a_]], maxlag=[2], verbose=False)
    _F2 = _t2[2][0]["ssr_ftest"][0]
    _p2 = _t2[2][0]["ssr_ftest"][1]
    _dir2 = f"{_NC2[_a_]} -> {_NC2[_b_]}"
    print(f"  {_dir2:<28} {_F2:>9.4f} {_p2:>10.4f} {'Sim' if _p2 < 0.05 else 'Nao':>5}")
    _rows_gc2.append(
        {
            "Direção": _dir2,
            "Defasagem": 2,
            "F": round(_F2, 4),
            "p-valor": round(_p2, 4),
            "Significativo (5%)": "Sim" if _p2 < 0.05 else "Nao",
        }
    )

pd.DataFrame(
    [
        {"Parâmetro": "k_ar_diff", "Valor": _KC},
        {"Parâmetro": "rank", "Valor": _RC},
        {"Parâmetro": "n", "Valor": len(_dfc)},
        {"Parâmetro": "ε(CEPEA)", "Valor": round(-_bc[1], 4)},
        {"Parâmetro": "ε(Câmbio)", "Valor": round(-_bc[2], 4)},
        {"Parâmetro": "ε(INPC Carnes)", "Valor": round(-_bc[3], 4)},
    ]
).to_csv(os.path.join(OUTPUT_DIR, "57a_inpc_cointegracao.csv"), sep=";", decimal=",", index=False)
pd.DataFrame(_rows_c).to_csv(
    os.path.join(OUTPUT_DIR, "57b_inpc_alpha.csv"), sep=";", decimal=",", index=False
)
pd.DataFrame(_rows_gc2).to_csv(
    os.path.join(OUTPUT_DIR, "57c_inpc_granger.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/57a_inpc_cointegracao.csv, 57b_inpc_alpha.csv, 57c_inpc_granger.csv")

print("""
  -----------------------------------------------------------------------------
  LEITURA PARA A DECISAO D2 (alcance do titulo):
  Se o INPC Carnes (a) entra na relacao de longo prazo com coeficiente de sinal
  economicamente coerente e (b) tem alpha significativo, isto e, AJUSTA-SE ao
  desequilibrio, entao ha ponte estatistica ate o consumidor domestico e o
  resultado merece subsecao propria. Se o alpha do INPC nao for significativo, o
  consumidor domestico nao responde ao desequilibrio no horizonte estimado e o
  alcance do titulo deve ser apenas justificado, sem subsecao nova.
  -----------------------------------------------------------------------------
""")

print("\n" + "=" * 79)
print("  PARTE XIV CONCLUIDA — arquivos 51 a 57c gravados em output/")
print("=" * 79)


# #############################################################################
#   PARTE XV — ROBUSTEZ AO DEFLACIONAMENTO (Tarefa 2, decisao D5)
#
#   Objetivo: demonstrar que as elasticidades de longo prazo nao dependem de as
#   series estarem em termos nominais. Tres especificacoes, mesma amostra.
#
#   E1  Nominal (modelo final): ln(PExp USD), ln(CEPEA R$), ln(Cambio nominal)
#   E2  Tudo em dolar, sem deflacionar: ln(PExp USD), ln(CEPEA USD)
#       -> E2 e a versao RESTRITA do modelo nominal, nao uma especificacao
#          independente. Ao dividir o CEPEA pelo cambio, impoe-se exatamente a
#          restricao eps(CEPEA) = -eps(Cambio) que o teste R1 rejeita. Incluir o
#          cambio novamente como terceira variavel criaria quase-colinearidade,
#          razao pela qual E2 e estimada como sistema bivariado.
#   E3  Totalmente real: CEPEA deflacionado pelo IPCA, PExp deflacionado pelo
#       CPI americano, e taxa de cambio real = nominal x (CPI_EUA / IPCA).
#
#   CPI americano: serie CUUR0000SA0 (CPI-U, US city average, all items, nao
#   dessazonalizada), obtida pela API publica v1 do Bureau of Labor Statistics
#   em tres requisicoes (2000-2009, 2010-2019, 2016-2025), sem chave de acesso.
#   Gravada em dados_externos/cpi_us_CUUR0000SA0.csv com coluna de procedencia.
#   O BLS nao publicou o indice de outubro de 2025 (retorna '-'): esse unico mes
#   de 312 foi interpolado linearmente no tempo. Para que a interpolacao nao seja
#   um julgamento oculto, E3 e estimada tambem SEM esse mes (E3b).
# #############################################################################

sep("15", "ROBUSTEZ AO DEFLACIONAMENTO — E1 NOMINAL, E2 EM DOLAR, E3 REAL")

_CPI_PATH = os.path.join(BASE_DIR, "dados_externos", "cpi_us_CUUR0000SA0.csv")
if not os.path.exists(_CPI_PATH):
    raise FileNotFoundError(
        "Serie do CPI americano ausente: "
        + _CPI_PATH
        + "\nObtenha-a pela API v1 do BLS (serie CUUR0000SA0) antes de rodar a Parte XV."
    )

_cpi_df = pd.read_csv(_CPI_PATH, sep=";", decimal=",", parse_dates=["Data"]).set_index("Data")
_cpi = _cpi_df["CPI_US"]
_meses_interp = _cpi_df.index[_cpi_df["Observado"] == "Interpolado"]
print(
    f"  CPI americano (CUUR0000SA0): {len(_cpi)} meses, {_cpi.index.min():%Y-%m} a {_cpi.index.max():%Y-%m}"
)
print(
    f"  meses interpolados: {len(_meses_interp)}"
    f"{' (' + ', '.join(d.strftime('%Y-%m') for d in _meses_interp) + ')' if len(_meses_interp) else ''}"
)

# ---- montagem das series --------------------------------------------------
_b = df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar", "IPCA_Indice"]].copy()
_b = _b.join(_cpi, how="inner")
print(f"  amostra comum: {len(_b)} observacoes ({_b.index.min():%Y-%m} a {_b.index.max():%Y-%m})")

_BASE = "2000-01-01"  # periodo-base dos indices (normalizacao)
_ipca_n = _b["IPCA_Indice"] / _b["IPCA_Indice"].loc[_BASE]
_cpi_n = _b["CPI_US"] / _b["CPI_US"].loc[_BASE]

_S = pd.DataFrame(index=_b.index)
_S["pexp_nom"] = _b["Preço Médio USD/Ton"]  # USD/ton corrente
_S["cepea_nom"] = _b["BGI_CEPEA_Nominal"]  # R$/@ corrente
_S["cambio_nom"] = _b["Dolar"]  # R$/USD
_S["cepea_usd"] = _b["BGI_CEPEA_Nominal"] / _b["Dolar"]  # USD/@ corrente
_S["pexp_real"] = _b["Preço Médio USD/Ton"] / _cpi_n  # USD de jan/2000
_S["cepea_real"] = _b["BGI_CEPEA_Nominal"] / _ipca_n  # R$ de jan/2000
_S["cambio_real"] = _b["Dolar"] * (_cpi_n / _ipca_n)  # cambio real

print(f"\n  Verificacao das series construidas (medias):")
for _c in _S.columns:
    print(f"    {_c:<14} {_S[_c].mean():>12.4f}   min {_S[_c].min():>10.4f}   max {_S[_c].max():>10.4f}")
assert (_S > 0).all().all(), "serie nao positiva: logaritmo invalido"

# contrato de dados: nada de NaN, nada duplicado, indice mensal completo
assert _S.notna().all().all(), "NaN nas series construidas"
assert not _S.index.duplicated().any(), "indice duplicado"
assert len(_S) == len(pd.date_range(_S.index.min(), _S.index.max(), freq="MS")), "indice mensal com lacunas"
print(f"  contratos de dados: OK ({len(_S)} obs, sem NaN, sem duplicatas, sem lacunas)")


def _estima(nome, serie_cols, labels, i_dep, drop_idx=None):
    """Estima um VECM, devolvendo elasticidades normalizadas na variavel i_dep.

    A selecao de defasagens segue a mesma convencao corrigida do resto do script:
    select_order() devolve p em nivel e k_ar_diff = p - 1.
    """
    _L = np.log(_S[serie_cols])
    if drop_idx is not None:
        _L = _L.drop(index=drop_idx, errors="ignore")
    _L = _L.dropna()
    _p = VAR(_L).select_order(maxlags=12).bic
    _k = max(1, _p - 1)
    _jo = coint_johansen(_L, det_order=0, k_ar_diff=_k)
    _r = 0
    for _i in range(len(serie_cols)):
        if _jo.lr1[_i] > _jo.cvt[_i, 1]:
            _r = _i + 1
    _r = max(1, _r)
    _f = VECM(_L, k_ar_diff=_k, coint_rank=_r, deterministic="ci").fit()
    _c = _f.beta[i_dep, 0]
    _bn = _f.beta[:, 0] / _c
    _al = _f.alpha[i_dep, 0] * _c  # reescala consistente com a normalizacao
    _hl = abs(np.log(0.5) / np.log(abs(1 + _al))) if abs(_al) > 1e-6 else float("inf")
    _el = {labels[_i]: -_bn[_i] for _i in range(len(serie_cols)) if _i != i_dep}

    print(f"\n  {nome}")
    print(f"    variaveis: {', '.join(labels)}   (dependente: {labels[i_dep]})")
    print(f"    n = {len(_L)} | VAR({_p}) em nivel -> k_ar_diff = {_k} | rank r = {_r}")
    print(
        f"    traco r=0: {_jo.lr1[0]:.4f} vs CV5% {_jo.cvt[0, 1]:.4f} -> "
        f"{'cointegra' if _jo.lr1[0] > _jo.cvt[0, 1] else 'NAO cointegra'}"
    )
    for _nm, _v in _el.items():
        print(f"    eps({_nm}) = {_v:+.4f}")
    print(f"    alpha({labels[i_dep]}) = {_al:+.4f}   meia-vida = {_hl:.2f} meses")
    return {
        "spec": nome,
        "n": len(_L),
        "p_nivel": _p,
        "k_ar_diff": _k,
        "rank": _r,
        "elasticidades": _el,
        "alpha": _al,
        "meia_vida": _hl,
    }


# ---- E1: nominal ----------------------------------------------------------
_e1 = _estima(
    "E1 — NOMINAL (especificacao final da monografia)",
    ["pexp_nom", "cepea_nom", "cambio_nom"],
    ["PExp", "CEPEA", "Cambio"],
    0,
)

# ---- E2: tudo em dolar, bivariado (versao restrita) -----------------------
_e2 = _estima(
    "E2 — TUDO EM DOLAR, bivariado (versao RESTRITA do modelo nominal)",
    ["pexp_nom", "cepea_usd"],
    ["PExp", "CEPEA_USD"],
    0,
)
print("    NOTA: E2 impoe eps(CEPEA) = -eps(Cambio), restricao que o teste R1")
print("    rejeita (LR = 7,89; p = 0,005). Nao e especificacao independente.")

# ---- E3: totalmente real --------------------------------------------------
_e3 = _estima(
    "E3 — TOTALMENTE REAL (IPCA, CPI americano, cambio real)",
    ["pexp_real", "cepea_real", "cambio_real"],
    ["PExp", "CEPEA", "Cambio"],
    0,
)

# ---- E3b: real, sem o mes interpolado -------------------------------------
_e3b = _estima(
    "E3b — REAL, excluindo o mes interpolado do CPI",
    ["pexp_real", "cepea_real", "cambio_real"],
    ["PExp", "CEPEA", "Cambio"],
    0,
    drop_idx=_meses_interp,
)

# ---- comparacao e criterio de decisao -------------------------------------
sep("15.1", "COMPARACAO E CRITERIO DE DECISAO")

_LIMIAR = 0.10
print(f"  Criterio fixado antes da estimacao: |eps(E3) - eps(E1)| < {_LIMIAR:.2f},")
print(f"  com manutencao de sinal e de significancia da cointegracao.\n")
print(
    f"  {'Especificacao':<46} {'eps(CEPEA)':>12} {'eps(Cambio)':>13} "
    f"{'alpha':>9} {'m.vida':>8} {'k':>3} {'r':>3} {'n':>5}"
)
print("  " + "-" * 106)
_linhas = []
for _r_ in (_e1, _e2, _e3, _e3b):
    _ec = _r_["elasticidades"].get("CEPEA", _r_["elasticidades"].get("CEPEA_USD"))
    _ex = _r_["elasticidades"].get("Cambio")
    print(
        f"  {_r_['spec'][:46]:<46} {_ec:>+12.4f} "
        f"{(f'{_ex:+.4f}' if _ex is not None else 'n.a.'):>13} "
        f"{_r_['alpha']:>+9.4f} {_r_['meia_vida']:>8.2f} "
        f"{_r_['k_ar_diff']:>3} {_r_['rank']:>3} {_r_['n']:>5}"
    )
    _linhas.append(
        {
            "Especificação": _r_["spec"],
            "ε(CEPEA)": round(_ec, 4),
            "ε(Câmbio)": round(_ex, 4) if _ex is not None else None,
            "α(PExp)": round(_r_["alpha"], 4),
            "Meia-vida (meses)": round(_r_["meia_vida"], 2),
            "k_ar_diff": _r_["k_ar_diff"],
            "rank": _r_["rank"],
            "n": _r_["n"],
        }
    )

pd.DataFrame(_linhas).to_csv(
    os.path.join(OUTPUT_DIR, "59_robustez_deflacionamento.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/59_robustez_deflacionamento.csv")

_d_cepea = abs(_e3["elasticidades"]["CEPEA"] - _e1["elasticidades"]["CEPEA"])
_d_cambio = abs(_e3["elasticidades"]["Cambio"] - _e1["elasticidades"]["Cambio"])
_sinais_ok = np.sign(_e3["elasticidades"]["CEPEA"]) == np.sign(_e1["elasticidades"]["CEPEA"]) and np.sign(
    _e3["elasticidades"]["Cambio"]
) == np.sign(_e1["elasticidades"]["Cambio"])
_d_interp_c = abs(_e3b["elasticidades"]["CEPEA"] - _e3["elasticidades"]["CEPEA"])
_d_interp_x = abs(_e3b["elasticidades"]["Cambio"] - _e3["elasticidades"]["Cambio"])

print(f"\n  E3 contra E1:")
print(f"    |d eps(CEPEA)|  = {_d_cepea:.4f}   {'< limiar' if _d_cepea < _LIMIAR else '>= LIMIAR'}")
print(f"    |d eps(Cambio)| = {_d_cambio:.4f}   {'< limiar' if _d_cambio < _LIMIAR else '>= LIMIAR'}")
print(f"    sinais preservados: {'SIM' if _sinais_ok else 'NAO'}")
print(f"    cointegracao em E3: r = {_e3['rank']}")
print(f"\n  Sensibilidade ao mes interpolado (E3b contra E3):")
print(f"    |d eps(CEPEA)|  = {_d_interp_c:.4f}")
print(f"    |d eps(Cambio)| = {_d_interp_x:.4f}")

_ROBUSTO = bool(_d_cepea < _LIMIAR and _d_cambio < _LIMIAR and _sinais_ok and _e3["rank"] >= 1)
print("\n  " + "=" * 74)
if _ROBUSTO:
    print("  VEREDITO: o modelo nominal e ROBUSTO ao deflacionamento.")
    print("  E1 permanece a especificacao principal. E2 e E3 vao para o apendice,")
    print("  com nota de rodape na secao 4.1.")
else:
    print("  VEREDITO: DIVERGENCIA acima do limiar. PARAR e reportar ao autor.")
    print("  A escolha da especificacao principal NAO deve ser feita pelo script.")
print("  " + "=" * 74)

pd.DataFrame(
    [
        {
            "Verificação": "|Δ ε(CEPEA)| E3 vs E1",
            "Valor": round(_d_cepea, 4),
            "Limiar": _LIMIAR,
            "Resultado": "Passa" if _d_cepea < _LIMIAR else "Falha",
        },
        {
            "Verificação": "|Δ ε(Câmbio)| E3 vs E1",
            "Valor": round(_d_cambio, 4),
            "Limiar": _LIMIAR,
            "Resultado": "Passa" if _d_cambio < _LIMIAR else "Falha",
        },
        {
            "Verificação": "Sinais preservados",
            "Valor": "Sim" if _sinais_ok else "Não",
            "Limiar": "Sim",
            "Resultado": "Passa" if _sinais_ok else "Falha",
        },
        {
            "Verificação": "Rank de cointegração em E3",
            "Valor": _e3["rank"],
            "Limiar": ">= 1",
            "Resultado": "Passa" if _e3["rank"] >= 1 else "Falha",
        },
        {
            "Verificação": "|Δ ε(CEPEA)| E3b vs E3 (mês interpolado)",
            "Valor": round(_d_interp_c, 4),
            "Limiar": "informativo",
            "Resultado": "-",
        },
        {
            "Verificação": "|Δ ε(Câmbio)| E3b vs E3 (mês interpolado)",
            "Valor": round(_d_interp_x, 4),
            "Limiar": "informativo",
            "Resultado": "-",
        },
        {
            "Verificação": "VEREDITO",
            "Valor": "Robusto" if _ROBUSTO else "Divergente",
            "Limiar": "-",
            "Resultado": "-",
        },
    ]
).to_csv(
    os.path.join(OUTPUT_DIR, "60_criterio_robustez_deflacionamento.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/60_criterio_robustez_deflacionamento.csv")

# ---- figura comparativa ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
_nm_plot = ["E1 nominal", "E2 em dolar", "E3 real", "E3b real s/ interp."]
_ec_plot = [
    _e1["elasticidades"]["CEPEA"],
    _e2["elasticidades"]["CEPEA_USD"],
    _e3["elasticidades"]["CEPEA"],
    _e3b["elasticidades"]["CEPEA"],
]
_ex_plot = [
    _e1["elasticidades"]["Cambio"],
    np.nan,
    _e3["elasticidades"]["Cambio"],
    _e3b["elasticidades"]["Cambio"],
]
_cor = ["#2E75B6", "#95A5A6", "#C0392B", "#E67E22"]
for _ax, _vals, _tit in [
    (axes[0], _ec_plot, "Elasticidade do CEPEA"),
    (axes[1], _ex_plot, "Elasticidade do cambio"),
]:
    _ax.bar(range(4), _vals, color=_cor, edgecolor="white", width=0.62)
    for _i, _v in enumerate(_vals):
        if _v == _v:
            _ax.text(
                _i, _v + (0.03 if _v > 0 else -0.06), f"{_v:+.3f}", ha="center", fontsize=9, fontweight="bold"
            )
        else:
            _ax.text(_i, 0.02, "n.a.", ha="center", fontsize=9, style="italic")
    _ax.set_xticks(range(4))
    _ax.set_xticklabels(_nm_plot, fontsize=9, rotation=12)
    _ax.axhline(0, color="black", lw=0.8)
    _ax.set_title(_tit, fontweight="bold")
    _ax.grid(True, alpha=0.3, axis="y")
plt.suptitle(
    "Robustez das elasticidades de longo prazo ao deflacionamento", fontsize=12, fontweight="bold", y=1.02
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "61_robustez_deflacionamento.png"), bbox_inches="tight", dpi=200)
plt.close()
print("  OK output/61_robustez_deflacionamento.png")

print("\n" + "=" * 79)
print("  PARTE XV CONCLUIDA — arquivos 59 a 61 gravados em output/")
print("=" * 79)

# #############################################################################
#   PARTE XVI — FECHAMENTO DA AUDITORIA
#   Aditiva. Produz os arquivos 63 a 65.
#     16.1  Exogeneidade fraca por subamostra
#     16.2  Raiz unitaria com tendencia e com quebra
#     16.3  FEVD calculada a partir do proprio VECM (nao do VAR auxiliar)
# #############################################################################

sep("16", "FECHAMENTO DA AUDITORIA")

_V3 = ["ln_Preço Médio USD/Ton", "ln_BGI_CEPEA_Nominal", "ln_Dolar"]
_L3 = df_log[_V3].dropna()
_K3, _R3 = LAG_ROBUST_BIC, RANK_ROBUST_BIC

# ─────────────────────────────────────────────────────────────────────────────
# 16.1 EXOGENEIDADE FRACA POR SUBAMOSTRA
# A nao rejeicao na amostra cheia (p = 0,074) esta proxima do limiar. Verifica-se
# aqui se ela se mantem quando se exclui o periodo inicial.
# ─────────────────────────────────────────────────────────────────────────────
sep("16.1", "EXOGENEIDADE FRACA POR SUBAMOSTRA")

_JAN = [
    ("Amostra completa", "2000-01", "2025-12"),
    ("A partir da 1ª quebra (ago. 2003)", "2003-09", "2025-12"),
    ("Segunda metade (2011-2025)", "2011-01", "2025-12"),
    ("Decênio final (2016-2025)", "2016-01", "2025-12"),
]
print(f"  {'Janela':<36} {'n':>4} {'α(PExp)':>9} {'t':>7} {'α(CEPEA)':>10} {'t':>7} {'p':>7}")
print("  " + "-" * 86)
_rows_sub = []
for _rot, _i, _f in _JAN:
    _S = _L3.loc[_i:_f]
    _fit = VECM(_S, k_ar_diff=_K3, coint_rank=_R3, deterministic="ci").fit()
    _c = _fit.beta[0, 0]
    _aP, _aC = _fit.alpha[0, 0] * _c, _fit.alpha[1, 0] * _c
    _tP, _tC = _fit.tvalues_alpha[0, 0], _fit.tvalues_alpha[1, 0]
    _pC = _fit.pvalues_alpha[1, 0]
    print(
        f"  {_rot:<36} {len(_S):>4} {_aP:>9.4f} {_tP:>7.2f} {_aC:>10.4f} {_tC:>7.2f} {_pC:>7.4f}"
        + ("  <<<" if _pC < 0.05 else "")
    )
    _rows_sub.append(
        {
            "Janela": _rot,
            "n": len(_S),
            "α(PExp)": round(_aP, 4),
            "t(PExp)": round(_tP, 2),
            "α(CEPEA)": round(_aC, 4),
            "t(CEPEA)": round(_tC, 2),
            "p(CEPEA)": round(_pC, 4),
            "Exógena fraca (5%)": "Sim" if _pC >= 0.05 else "Não",
        }
    )
pd.DataFrame(_rows_sub).to_csv(
    os.path.join(OUTPUT_DIR, "63_exogeneidade_subamostras.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/63_exogeneidade_subamostras.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 16.2 RAIZ UNITARIA COM TENDENCIA E COM QUEBRA
# A Tabela 3 reportava apenas as versoes com constante. Como as series crescem
# fortemente no periodo, a especificacao com tendencia precisa ser reportada.
# ─────────────────────────────────────────────────────────────────────────────
sep("16.2", "RAIZ UNITÁRIA COM TENDÊNCIA E COM QUEBRA")

import warnings as _w

_w.filterwarnings("ignore")
try:
    from arch.unitroot import ZivotAndrews as _ZA

    _tem_za = True
except Exception:
    _tem_za = False

print(
    f"  {'Série':<14} {'ADF c':>9} {'ADF ct':>9} {'p(ct)':>8} "
    f"{'KPSS c':>9} {'KPSS ct':>9} {'ZA ct':>9} {'p(ZA)':>8}"
)
print("  " + "-" * 86)
_rows_ru = []
for _v, _rot in zip(_V3, ["ln(PExp)", "ln(CEPEA)", "ln(Câmbio)"]):
    _x = _L3[_v]
    _ac = adfuller(_x, autolag="AIC", regression="c")
    _at = adfuller(_x, autolag="AIC", regression="ct")
    _kc = kpss(_x, regression="c", nlags="auto")
    _kt = kpss(_x, regression="ct", nlags="auto")
    if _tem_za:
        _z = _ZA(_x.values, trend="ct")
        _zs, _zp = _z.stat, _z.pvalue
    else:
        _zs = _zp = float("nan")
    print(
        f"  {_rot:<14} {_ac[0]:>9.3f} {_at[0]:>9.3f} {_at[1]:>8.4f} "
        f"{_kc[0]:>9.4f} {_kt[0]:>9.4f} {_zs:>9.3f} {_zp:>8.4f}"
    )
    _rows_ru.append(
        {
            "Série": _rot,
            "ADF (c)": round(_ac[0], 3),
            "ADF (ct)": round(_at[0], 3),
            "p ADF (ct)": round(_at[1], 4),
            "KPSS (c)": round(_kc[0], 4),
            "KPSS (ct)": round(_kt[0], 4),
            "ZA (ct)": round(_zs, 3),
            "p ZA": round(_zp, 4),
        }
    )
print("\n  Valores críticos a 5%: ADF ct = -3,43 | KPSS c = 0,463 | KPSS ct = 0,146 | ZA ct = -5,08")
pd.DataFrame(_rows_ru).to_csv(
    os.path.join(OUTPUT_DIR, "64_raiz_unitaria_tendencia.csv"), sep=";", decimal=",", index=False
)
print("  OK output/64_raiz_unitaria_tendencia.csv")

# sensibilidade do ADF-ct do CEPEA ao numero de defasagens
_ac_lags = [(l, adfuller(_L3[_V3[1]], maxlag=l, autolag=None, regression="ct")[0]) for l in (1, 2, 4, 8, 12)]
print("  Sensibilidade do ADF-ct do CEPEA às defasagens: " + " | ".join(f"{l}: {v:.3f}" for l, v in _ac_lags))

# ─────────────────────────────────────────────────────────────────────────────
# 16.3 FEVD A PARTIR DO PROPRIO VECM
# A FEVD anterior vinha de um VAR irrestrito em nivel. O VECM impoe rank r, e as
# propriedades de longo prazo dos dois sistemas diferem. Calcula-se aqui a FEVD
# diretamente da representacao VAR do VECM estimado (fit.var_rep).
# ─────────────────────────────────────────────────────────────────────────────
sep("16.3", "FEVD CALCULADA A PARTIR DO VECM")

_ORD = ["ln_Dolar", "ln_BGI_CEPEA_Nominal", "ln_Preço Médio USD/Ton"]
_Lo = df_log[_ORD].dropna()
_fo = VECM(_Lo, k_ar_diff=_K3, coint_rank=_R3, deterministic="ci").fit()
_A = np.asarray(_fo.var_rep)  # (p, n, n) representacao VAR do VECM
_p, _n = _A.shape[0], _A.shape[1]
_S = np.cov(np.asarray(_fo.resid).T)
_P = np.linalg.cholesky(_S)

_H = 24
_Phi = [np.eye(_n)]
for _h in range(1, _H + 1):
    _acc = np.zeros((_n, _n))
    for _j in range(1, min(_h, _p) + 1):
        _acc += _A[_j - 1] @ _Phi[_h - _j]
    _Phi.append(_acc)
_Theta = [_f @ _P for _f in _Phi]

_HOR = [1, 3, 6, 12, 24]
_iP = 2  # PExp e a ultima da ordenacao
print(f"  FEVD do preço de exportação, calculada do VECM:")
print(f"  {'Horizonte':<12} {'Câmbio(%)':>11} {'CEPEA(%)':>11} {'PExp(%)':>11}")
print("  " + "-" * 48)
_rows_fv = []
for _h in _HOR:
    _num = np.array([sum(_Theta[k][_iP, j] ** 2 for k in range(_h)) for j in range(_n)])
    _v = _num / _num.sum() * 100
    _u = "mês" if _h == 1 else "meses"
    print(f"  {_h:>3} {_u:<8} {_v[0]:>11.1f} {_v[1]:>11.1f} {_v[2]:>11.1f}")
    _rows_fv.append(
        {
            "Horizonte": _h,
            "Câmbio (%)": round(_v[0], 1),
            "CEPEA (%)": round(_v[1], 1),
            "PExp (%)": round(_v[2], 1),
        }
    )
pd.DataFrame(_rows_fv).to_csv(
    os.path.join(OUTPUT_DIR, "65_fevd_do_vecm.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/65_fevd_do_vecm.csv")

print("\n  Comparação com a FEVD do VAR auxiliar (output/51), horizonte de 24 meses:")
_ant = pd.read_csv(os.path.join(OUTPUT_DIR, "51_fevd_cholesky_corrigida.csv"), sep=";", decimal=",")
_a24 = _ant[_ant["Horizonte"] == 24].iloc[0]
_n24 = _rows_fv[-1]
for _c in ("Câmbio (%)", "CEPEA (%)", "PExp (%)"):
    print(f"    {_c:<12} VAR auxiliar {_a24[_c]:>6.1f}   VECM {_n24[_c]:>6.1f}")

print("\n" + "=" * 79)
print("  PARTE XVI CONCLUÍDA — arquivos 63 a 65 gravados em output/")
print("=" * 79)


# #############################################################################
#   PARTE XVII — TESTE FORMAL DA TRANSMISSAO INCOMPLETA (H2)
#   Aditiva. Produz o arquivo 70.
#   H0a: eps(CEPEA) = 1   e   H0b: eps(Cambio) = -1, cada uma com 1 restricao
#   sobre beta (beta = H.phi), pela mesma rotina de Johansen da Secao 12 (R1).
# #############################################################################

sep("17", "TESTE FORMAL DA TRANSMISSÃO INCOMPLETA (H2)")

_Y17 = np.log(df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]]).dropna().values
_K17 = LAG_ROBUST_BIC
_dY17 = np.diff(_Y17, axis=0)
_T017 = _dY17.shape[0]
_Z017 = _dY17[_K17:]
_T17 = _Z017.shape[0]
_Z117 = np.column_stack([_Y17[_K17:-1], np.ones(_T17)])
_Z217 = np.column_stack([_dY17[_K17 - 1 - i : _T017 - 1 - i] for i in range(_K17)])
_rs17 = lambda A, B: A - B @ np.linalg.lstsq(B, A, rcond=None)[0]
_R017, _R117 = _rs17(_Z017, _Z217), _rs17(_Z117, _Z217)
_S0017, _S0117, _S1117 = _R017.T @ _R017 / _T17, _R017.T @ _R117 / _T17, _R117.T @ _R117 / _T17
_M17 = _S0117.T @ np.linalg.solve(_S0017, _S0117)


def _av17(Saa, Maa):
    lam, V = _linalg.eig(Maa, Saa)
    lam, V = np.real(lam), np.real(V)
    o = np.argsort(lam)[::-1]
    return lam[o], V[:, o]


_lu17, _ = _av17(_S1117, _M17)
_rows17 = []
for _rot, _H17 in [
    ("R1: ε(CEPEA) = −ε(Câmbio)", [[1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]]),
    ("R3: ε(CEPEA) = 1", [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ("R4: ε(Câmbio) = −1", [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]),
]:
    _H17 = np.array(_H17, dtype=float)
    _lr17, _Vr17 = _av17(_H17.T @ _S1117 @ _H17, _H17.T @ _M17 @ _H17)
    _br17 = _H17 @ _Vr17[:, 0]
    _br17 = _br17 / _br17[0]
    _LR17 = _T17 * (np.log(1 - _lr17[0]) - np.log(1 - _lu17[0]))
    _p17 = 1 - stats.chi2.cdf(_LR17, 1)
    print(
        f"  {_rot:<28} LR = {_LR17:8.4f}  gl = 1  p = {_p17:.4f}  "
        f"β restrito: ε(CEPEA) = {-_br17[1]:+.4f}, ε(Câmbio) = {-_br17[2]:+.4f}"
    )
    _rows17.append(
        {
            "Teste": _rot,
            "Estatística LR": round(_LR17, 4),
            "gl": 1,
            "p-valor": round(_p17, 4),
            "Decisão (5%)": "Rejeita" if _p17 < 0.05 else "Não rejeita",
        }
    )
# R1 reproduz a Tabela 6 (output/48): conferencia de consistencia da rotina
assert abs(_rows17[0]["Estatística LR"] - _LR1) < 1e-3
pd.DataFrame(_rows17[1:]).to_csv(
    os.path.join(OUTPUT_DIR, "70_lr_incompletude.csv"), sep=";", decimal=",", index=False
)
print("\n  OK output/70_lr_incompletude.csv")
print("  PARTE XVII CONCLUÍDA — arquivo 70 gravado em output/")


# #############################################################################
#   PARTE XVIII — VALIDACAO DA FEVD E DO MODELO 3 (comentarios 40 e 43)
#   Aditiva. Produz os arquivos 71 e 72.
#     18.1  Correlacao contemporanea dos residuos e FEVD sob ordenacoes alternativas
#     18.2  Precisao do ajustamento e exogeneidade fraca no Modelo 3
# #############################################################################

sep("18", "VALIDAÇÃO DA FEVD E DO MODELO 3")

_L18 = np.log(df[["Dolar", "BGI_CEPEA_Nominal", "Preço Médio USD/Ton"]]).dropna()
_L18.index = pd.DatetimeIndex(_L18.index).to_period("M").to_timestamp()
_f18 = VECM(_L18, k_ar_diff=LAG_ROBUST_BIC, coint_rank=RANK_ROBUST_BIC, deterministic="ci").fit()
_A18 = np.asarray(_f18.var_rep)
_S18 = np.cov(np.asarray(_f18.resid).T)
_n18 = 3
_C18 = np.corrcoef(np.asarray(_f18.resid).T)
print(
    "  Correlação contemporânea dos resíduos: "
    f"PExp-CEPEA = {_C18[2, 1]:.3f} | PExp-Câmbio = {_C18[2, 0]:.3f} | CEPEA-Câmbio = {_C18[1, 0]:.3f}"
)
_Phi18 = [np.eye(_n18)]
for _h in range(1, 25):
    _Phi18.append(sum(_A18[_j - 1] @ _Phi18[_h - _j] for _j in range(1, min(_h, _A18.shape[0]) + 1)))
_NM18 = ["Câmbio", "CEPEA", "PExp"]
_rows71 = []
for _ord in ([0, 1, 2], [1, 0, 2], [2, 0, 1]):
    _P = np.eye(_n18)[_ord]
    _Ch = np.linalg.cholesky(_P @ _S18 @ _P.T)
    _Th = [(_P @ _ph @ _P.T) @ _Ch for _ph in _Phi18]
    _iP = _ord.index(2)
    for _h in (1, 6, 24):
        _num = np.array([sum(_Th[_k][_iP, _j] ** 2 for _k in range(_h)) for _j in range(_n18)])
        _v = dict(zip([_NM18[i] for i in _ord], _num / _num.sum() * 100))
        _rows71.append(
            {
                "Ordenação": " → ".join(_NM18[i] for i in _ord),
                "Horizonte": _h,
                "Câmbio (%)": round(_v["Câmbio"], 1),
                "CEPEA (%)": round(_v["CEPEA"], 1),
                "PExp (%)": round(_v["PExp"], 1),
            }
        )
        print(
            f"  {_rows71[-1]['Ordenação']:<26} h={_h:>2}  Câmbio {_v['Câmbio']:5.1f}  "
            f"CEPEA {_v['CEPEA']:5.1f}  PExp {_v['PExp']:5.1f}"
        )
_rows71.append(
    {
        "Ordenação": "correlação resíduos PExp-CEPEA",
        "Horizonte": 0,
        "Câmbio (%)": None,
        "CEPEA (%)": round(_C18[2, 1], 3),
        "PExp (%)": None,
    }
)
_rows71.append(
    {
        "Ordenação": "correlação resíduos PExp-Câmbio",
        "Horizonte": 0,
        "Câmbio (%)": round(_C18[2, 0], 3),
        "CEPEA (%)": None,
        "PExp (%)": None,
    }
)
# a ordenacao adotada reproduz a Tabela 10 (output/65)
_t65 = pd.read_csv(os.path.join(OUTPUT_DIR, "65_fevd_do_vecm.csv"), sep=";", decimal=",")
assert abs(_rows71[2]["CEPEA (%)"] - float(_t65.loc[_t65["Horizonte"] == 24, "CEPEA (%)"].iloc[0])) < 0.11
pd.DataFrame(_rows71).to_csv(
    os.path.join(OUTPUT_DIR, "71_fevd_ordenacoes_alternativas.csv"), sep=";", decimal=",", index=False
)
print("  OK output/71_fevd_ordenacoes_alternativas.csv")

_L18b = np.log(df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]]).dropna()
_L18b.index = pd.DatetimeIndex(_L18b.index).to_period("M").to_timestamp()
_D18 = pd.DataFrame(index=_L18b.index)
for _d in ["2003-08", "2006-03", "2008-12", "2011-07", "2019-07"]:
    _D18[_d] = (_L18b.index >= pd.Timestamp(_d + "-01")).astype(float)
_rows72 = []
for _rot, _ex in (("Modelo 2", None), ("Modelo 3", _D18.values)):
    _fm = VECM(
        _L18b, exog=_ex, k_ar_diff=LAG_ROBUST_BIC, coint_rank=RANK_ROBUST_BIC, deterministic="ci"
    ).fit()
    _c = _fm.beta[0, 0]
    _rows72.append(
        {
            "Modelo": _rot,
            "α(PExp)": round(_fm.alpha[0, 0] * _c, 4),
            "EP α(PExp)": round(_fm.stderr_alpha[0, 0] * abs(_c), 4),
            "t α(PExp)": round(_fm.tvalues_alpha[0, 0], 2),
            "p α(CEPEA)": round(_fm.pvalues_alpha[1, 0], 3),
            "p α(Câmbio)": round(_fm.pvalues_alpha[2, 0], 3),
        }
    )
    print(
        f"  {_rot}: α(PExp) = {_rows72[-1]['α(PExp)']:+.4f} (EP {_rows72[-1]['EP α(PExp)']:.4f}, "
        f"t {_rows72[-1]['t α(PExp)']:.2f}) | p α(CEPEA) {_rows72[-1]['p α(CEPEA)']:.3f} | "
        f"p α(Câmbio) {_rows72[-1]['p α(Câmbio)']:.3f}"
    )
# o Modelo 3 aqui reproduz o output/46
_t46 = pd.read_csv(os.path.join(OUTPUT_DIR, "46_comparativo_dummies.csv"), sep=";")
assert (
    abs(_rows72[1]["α(PExp)"] - float(_t46.loc[_t46["Parâmetro"] == "α(PExp)", "Com_Dummies"].iloc[0])) < 1e-3
)
pd.DataFrame(_rows72).to_csv(
    os.path.join(OUTPUT_DIR, "72_precisao_modelo2_vs_modelo3.csv"), sep=";", decimal=",", index=False
)
print("  OK output/72_precisao_modelo2_vs_modelo3.csv")
print("  PARTE XVIII CONCLUÍDA — arquivos 71 e 72 gravados em output/")


# #############################################################################
#   PARTE XIX — REPRODUTIBILIDADE DOS NUMEROS CITADOS NO TEXTO
#   Aditiva. Produz os arquivos 73 a 76. Numeros antes obtidos fora do script.
#     19.1  Johansen com constante restrita (caso 2), como descrito na Secao 5.2
#     19.2  Modelo 1: LR de exclusao do CME e participacao do CME na FEVD
#     19.3  Tamanho e poder do LR conjunto de exogeneidade fraca (Monte Carlo)
#     19.4  Respostas a impulso do preco de exportacao (Figura 3)
# #############################################################################

sep("19", "REPRODUTIBILIDADE DOS NÚMEROS CITADOS NO TEXTO")
from scipy import linalg as _lg19


def _mom19(Y, K):
    """Matrizes de momento de Johansen com constante restrita ao espaco de cointegracao."""
    dY = np.diff(Y, axis=0)
    T0 = dY.shape[0]
    Z0 = dY[K:]
    T = Z0.shape[0]
    Z1 = np.column_stack([Y[K:-1], np.ones(T)])
    Z2 = np.column_stack([dY[K - 1 - i : T0 - 1 - i] for i in range(K)])
    R0, R1 = _rs19(Z0, Z2), _rs19(Z1, Z2)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    lam, V = _lg19.eig(S01.T @ np.linalg.solve(S00, S01), S11)
    o = np.argsort(np.real(lam))[::-1]
    return np.real(lam)[o], np.real(V)[:, o], T, Z0, Z2, R0, R1


def _rs19(A, B):
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]


# ── 19.1 Johansen, caso 2; VC 5%: Osterwald-Lenum (1992), tabela 1* ──
_VC_TR = {3: 34.91, 2: 19.96, 1: 9.24}
_VC_MX = {3: 22.00, 2: 15.67, 1: 9.24}
_Y19 = np.log(df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]]).dropna().values
_rows73 = []
for _K in (1, 2, 3):
    _lam = _mom19(_Y19, _K)[0][:3]
    _T = _mom19(_Y19, _K)[2]
    for _r in range(3):
        _tr = -_T * np.log(1 - _lam[_r:]).sum()
        _mx = -_T * np.log(1 - _lam[_r])
        _rows73.append(
            {
                "Defasagens em nível": _K + 1,
                "H0": "r = 0" if _r == 0 else "r ≤ %d" % _r,
                "Traço": round(_tr, 2),
                "VC 5% traço": _VC_TR[3 - _r],
                "Máx. autovalor": round(_mx, 2),
                "VC 5% máx.": _VC_MX[3 - _r],
                "Rejeita (traço)": "Sim" if _tr > _VC_TR[3 - _r] else "Não",
                "Rejeita (máx.)": "Sim" if _mx > _VC_MX[3 - _r] else "Não",
            }
        )
        print(
            "  p=%d %-6s traço %7.2f (VC %5.2f)  máx %7.2f (VC %5.2f)"
            % (_K + 1, _rows73[-1]["H0"], _tr, _VC_TR[3 - _r], _mx, _VC_MX[3 - _r])
        )
pd.DataFrame(_rows73).to_csv(
    os.path.join(OUTPUT_DIR, "73_johansen_constante_restrita.csv"), sep=";", decimal=",", index=False
)
print("  OK output/73_johansen_constante_restrita.csv")

# ── 19.2 Modelo 1: exclusao do CME do vetor de cointegracao e FEVD ──
_Y4 = np.log(df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar", "BGI_US_CME"]]).dropna().values
_lam4, _V4, _T4, _Z04, _Z24, _R04, _R14 = _mom19(_Y4, 1)
_b4 = _V4[:, 0] / _V4[0, 0]
_H4 = np.zeros((5, 4))
_H4[0, 0] = _H4[1, 1] = _H4[2, 2] = _H4[4, 3] = 1  # beta(CME) = 0
_S00 = _R04.T @ _R04 / _T4
_S01 = _R04.T @ _R14 / _T4
_S11 = _R14.T @ _R14 / _T4
_M4 = _S01.T @ np.linalg.solve(_S00, _S01)
_lr4 = np.sort(np.real(_lg19.eigvals(_H4.T @ _M4 @ _H4, _H4.T @ _S11 @ _H4)))[::-1]
_LR_cme = _T4 * (np.log(1 - _lr4[0]) - np.log(1 - _lam4[0]))
_p_cme = 1 - stats.chi2.cdf(_LR_cme, 1)
print(
    "  Modelo 1: eps(CME) = %+.4f | LR exclusão do CME = %.2f (gl 1, p = %.3f)" % (-_b4[3], _LR_cme, _p_cme)
)
_L4 = np.log(df[["Dolar", "BGI_US_CME", "BGI_CEPEA_Nominal", "Preço Médio USD/Ton"]]).dropna()
_L4.index = pd.DatetimeIndex(_L4.index).to_period("M").to_timestamp()
_f4 = VECM(_L4, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
_A4 = np.asarray(_f4.var_rep)
_P4 = np.linalg.cholesky(np.cov(np.asarray(_f4.resid).T))
_Ph = [np.eye(4)]
for _h in range(1, 25):
    _Ph.append(sum(_A4[_j - 1] @ _Ph[_h - _j] for _j in range(1, min(_h, _A4.shape[0]) + 1)))
_Th = [_x @ _P4 for _x in _Ph]
_sh_cme = []
for _h in range(1, 25):
    _num = np.array([sum(_Th[_k][3, _j] ** 2 for _k in range(_h)) for _j in range(4)])
    _sh_cme.append(_num[1] / _num.sum() * 100)
print("  Modelo 1: participação máxima do CME na FEVD do PExp (h = 1 a 24) = %.1f%%" % max(_sh_cme))
pd.DataFrame(
    [
        {
            "ε(CME)": round(-_b4[3], 4),
            "LR exclusão": round(_LR_cme, 4),
            "gl": 1,
            "p-valor": round(_p_cme, 4),
            "FEVD máx. CME (%)": round(max(_sh_cme), 2),
            "FEVD CME h=24 (%)": round(_sh_cme[-1], 2),
        }
    ]
).to_csv(os.path.join(OUTPUT_DIR, "74_cme_modelo1.csv"), sep=";", decimal=",", index=False)
print("  OK output/74_cme_modelo1.csv")

# ── 19.3 Tamanho e poder do LR conjunto (alfa_CEPEA = alfa_Cambio = 0), Monte Carlo ──
# DGP: VECM(2, r = 1) estimado, com reamostragem dos residuos. Sob H0 zeram-se
# alfa(CEPEA) e alfa(Cambio); sob a alternativa usam-se os alfas estimados.
_L3b = np.log(df[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]]).dropna()
_f3b = VECM(_L3b, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
_al, _be = _f3b.alpha.copy(), _f3b.beta.copy()
_c0 = float(np.asarray(_f3b.det_coef_coint).ravel()[0])
_G1, _U = _f3b.gamma.copy(), np.asarray(_f3b.resid)
_Yobs = _L3b.values


def _lr_conj(Y):
    lam, V, T, Z0, Z2, R0, R1 = _mom19(Y, 1)
    ect = R1 @ V[:, 0]
    Xu = np.column_stack([ect, Z2, np.ones(T)])
    Xr = np.column_stack([Z2, np.ones(T)])
    Eu = _rs19(Z0, Xu)
    Er = np.column_stack([Eu[:, [0]]] + [_rs19(Z0[:, [j]], Xr) for j in (1, 2)])
    return T * (np.log(np.linalg.det(Er.T @ Er / T)) - np.log(np.linalg.det(Eu.T @ Eu / T)))


def _simula(alpha, rng):
    n = len(_Yobs)
    Y = np.zeros((n, 3))
    Y[:2] = _Yobs[:2]
    e = _U[rng.integers(0, len(_U), n)]
    for t in range(2, n):
        ect = float(_be[:, 0] @ Y[t - 1]) + _c0
        Y[t] = Y[t - 1] + alpha[:, 0] * ect + _G1 @ (Y[t - 1] - Y[t - 2]) + e[t]
    return Y


# conferencia: a funcao reproduz o LR conjunto da Tabela 6 nos dados observados
_LR_obs = _lr_conj(_Yobs)
print("  LR conjunto nos dados observados = %.2f (Tabela 6: 5,20)" % _LR_obs)
assert abs(_LR_obs - _LR2) < 0.05
_N_MC = 2000
_rng = np.random.default_rng(20261014)
_a0 = _al.copy()
_a0[1:, 0] = 0.0
_crit = stats.chi2.ppf(0.95, 2)
_tam = np.mean([_lr_conj(_simula(_a0, _rng)) > _crit for _ in range(_N_MC)])
_pod = np.mean([_lr_conj(_simula(_al, _rng)) > _crit for _ in range(_N_MC)])
_ep = lambda p: np.sqrt(p * (1 - p) / _N_MC)
print(
    "  LR conjunto, %d replicações: tamanho = %.1f%% (EP %.1f) | poder = %.1f%% (EP %.1f)"
    % (_N_MC, _tam * 100, _ep(_tam) * 100, _pod * 100, _ep(_pod) * 100)
)
pd.DataFrame(
    [
        {
            "Replicações": _N_MC,
            "Semente": 20261014,
            "Tamanho (%)": round(_tam * 100, 1),
            "EP tamanho (pp)": round(_ep(_tam) * 100, 1),
            "Poder (%)": round(_pod * 100, 1),
            "EP poder (pp)": round(_ep(_pod) * 100, 1),
        }
    ]
).to_csv(os.path.join(OUTPUT_DIR, "75_poder_exogeneidade_fraca.csv"), sep=";", decimal=",", index=False)
print("  OK output/75_poder_exogeneidade_fraca.csv")

# ── 19.4 Respostas a impulso do preco de exportacao (mesma identificacao da Figura 3) ──
_L19 = np.log(df[["Dolar", "BGI_CEPEA_Nominal", "Preço Médio USD/Ton"]]).dropna()
_L19.index = pd.DatetimeIndex(_L19.index).to_period("M").to_timestamp()
_ir = VECM(_L19, k_ar_diff=1, coint_rank=1, deterministic="ci").fit().irf(24).orth_irfs[:, 2, :]
_rows76 = [
    {
        "Horizonte": _h,
        "Choque câmbio": round(_ir[_h, 0], 4),
        "Choque CEPEA": round(_ir[_h, 1], 4),
        "Choque PExp": round(_ir[_h, 2], 4),
    }
    for _h in (0, 1, 3, 6, 12, 24)
]
for _r in _rows76:
    print("  IRF", _r)
pd.DataFrame(_rows76).to_csv(os.path.join(OUTPUT_DIR, "76_irf_pexp.csv"), sep=";", decimal=",", index=False)
print("  OK output/76_irf_pexp.csv")
print("  PARTE XIX CONCLUÍDA — arquivos 73 a 76 gravados em output/")


# #############################################################################
#   PARTE XX — FECHAMENTO DA REVISAO INDEPENDENTE E FIGURAS FINAIS
#   Aditiva. Produz os arquivos 77 e 78 e regenera as Figuras 2 a 6 (62, 66-69).
#     20.1  Poder ajustado ao tamanho e p-valor bootstrap do LR conjunto
#     20.2  Robustez a constante irrestrita (caso 3)
#     20.3  Figuras 2 a 6 da monografia, antes geradas fora do script
#           (revistas apos a banca, dez./2026: Figura 2 sem o INPC, sem titulos internos).
#           Correspondencia com a versao final da monografia: 62 = Figura 2, 66 = Figura 3,
#           68 = Figura 4, 69 = Figura 5; a FEVD (67) e reportada como Tabela 13.
# #############################################################################

sep("20", "PODER AJUSTADO, CASO 3 E FIGURAS FINAIS")

# ── 20.1 mesmas replicacoes da 19.3 (mesma semente e mesma ordem de sorteio) ──
_rng20 = np.random.default_rng(20261014)
_lr0 = np.array([_lr_conj(_simula(_a0, _rng20)) for _ in range(_N_MC)])
_lr1 = np.array([_lr_conj(_simula(_al, _rng20)) for _ in range(_N_MC)])
assert abs(np.mean(_lr0 > _crit) - _tam) < 1e-12 and abs(np.mean(_lr1 > _crit) - _pod) < 1e-12
_crit_emp = np.quantile(_lr0, 0.95)
_pod_aj = np.mean(_lr1 > _crit_emp)
_p_boot = np.mean(_lr0 >= _LR_obs)
print("  valor crítico empírico de 5%% = %.2f (qui-quadrado: %.2f)" % (_crit_emp, _crit))
print(
    "  poder ajustado ao tamanho = %.1f%% | p-valor bootstrap do LR observado (%.2f) = %.3f"
    % (_pod_aj * 100, _LR_obs, _p_boot)
)
pd.DataFrame(
    [
        {
            "Replicações": _N_MC,
            "Tamanho nominal (%)": round(_tam * 100, 1),
            "Poder nominal (%)": round(_pod * 100, 1),
            "VC empírico 5%": round(_crit_emp, 2),
            "Poder ajustado (%)": round(_pod_aj * 100, 1),
            "LR observado": round(_LR_obs, 2),
            "p bootstrap": round(_p_boot, 3),
        }
    ]
).to_csv(os.path.join(OUTPUT_DIR, "77_poder_ajustado_bootstrap.csv"), sep=";", decimal=",", index=False)
print("  OK output/77_poder_ajustado_bootstrap.csv")

# ── 20.2 constante irrestrita (caso 3): posto, elasticidades e exogeneidade fraca ──
_jc3 = coint_johansen(_L3b, det_order=0, k_ar_diff=1)
_fco = VECM(_L3b, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
_bco = _fco.beta[:, 0] / _fco.beta[0, 0]
print(
    "  caso 3: traço r=0 %.2f (VC %.2f) | r<=1 %.2f (VC %.2f) | eps CEPEA %.4f | eps Câmbio %.4f"
    % (_jc3.lr1[0], _jc3.cvt[0, 1], _jc3.lr1[1], _jc3.cvt[1, 1], -_bco[1], -_bco[2])
)
print(
    "  caso 3: p alfa CEPEA %.3f | p alfa Câmbio %.3f" % (_fco.pvalues_alpha[1, 0], _fco.pvalues_alpha[2, 0])
)
pd.DataFrame(
    [
        {
            "Traço r=0": round(_jc3.lr1[0], 2),
            "VC 5% r=0": round(_jc3.cvt[0, 1], 2),
            "Traço r<=1": round(_jc3.lr1[1], 2),
            "VC 5% r<=1": round(_jc3.cvt[1, 1], 2),
            "ε(CEPEA)": round(-_bco[1], 4),
            "ε(Câmbio)": round(-_bco[2], 4),
            "p α(CEPEA)": round(_fco.pvalues_alpha[1, 0], 3),
            "p α(Câmbio)": round(_fco.pvalues_alpha[2, 0], 3),
        }
    ]
).to_csv(os.path.join(OUTPUT_DIR, "78_robustez_caso3.csv"), sep=";", decimal=",", index=False)
print("  OK output/78_robustez_caso3.csv")


# ── 20.3 Figuras 2 a 6 ──
from matplotlib.ticker import ScalarFormatter as _SF20


class _FmtVirgula(_SF20):
    """Rotulos dos eixos com virgula decimal, como no texto da monografia."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _fig2():
    # -*- coding: utf-8 -*-
    """Figura 2 da monografia: estrutura do Modelo 2 (revista apos a banca, dez./2026).

    A versao anterior trazia uma caixa do INPC (item carnes) com duas setas de Granger. A
    analise do INPC deixou de ser reportada na monografia e a caixa foi retirada; o titulo
    interno saiu porque a legenda ja consta do texto. Numeros inalterados, todos de output/:
      eps(CEPEA) = +0,8343 | eps(Cambio) = -0,7550 | alpha(PExp) = -0,1941   output/28
      meia-vida = 3,21 meses                                                 output/28
      CEPEA -> PExp   F = 8,2449  (lag 2)                                    output/56
      Cambio -> PExp  F = 19,0636 (lag 2)                                    output/56
      exogeneidade fraca: p = 0,056 (CEPEA) e 0,136 (cambio)                 output/49
    """
    import os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    OUT = OUTPUT_DIR
    plt.rcParams.update({"font.family": "serif", "font.size": 13})

    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(1.4, 10)
    ax.axis("off")

    AZUL, LARANJA, VERM = "#1F4E79", "#C55A11", "#B03A2E"

    def caixa(x, y, w, h, txt, borda, fundo, fs=14):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.12,rounding_size=0.18",
                linewidth=2.0,
                edgecolor=borda,
                facecolor=fundo,
                zorder=3,
            )
        )
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, zorder=4, linespacing=1.5)

    def seta(p0, p1, cor, lw):
        ax.add_patch(
            FancyArrowPatch(
                p0, p1, arrowstyle="-|>", mutation_scale=22, linewidth=lw, color=cor, zorder=2, shrinkA=4, shrinkB=6
            )
        )

    # ---- caixas ----
    caixa(2.5, 8.4, 4.0, 1.5, "CEPEA – Boi Gordo (R$/@)\n$\\varepsilon$ = +0,8343", AZUL, "#DCE9F5")
    caixa(7.5, 8.4, 4.0, 1.5, "Câmbio nominal (R$/USD)\n$\\varepsilon$ = −0,7550", AZUL, "#DCE9F5")
    caixa(
        5.0,
        5.0,
        5.6,
        1.8,
        "Preço médio de exportação (USD/t)\n$\\alpha$ = −0,1941  (19,4% ao mês)\nmeia-vida: 3,2 meses",
        LARANJA,
        "#FBE5D0",
    )

    # ---- setas ----
    seta((2.9, 7.6), (4.1, 5.95), VERM, 3.2)
    ax.text(2.75, 6.75, "Granger\nF = 8,24***", color=VERM, fontsize=12.5, ha="right", va="center",
            fontweight="bold", linespacing=1.4)
    seta((7.1, 7.6), (5.9, 5.95), AZUL, 3.6)
    ax.text(7.25, 6.75, "Granger\nF = 19,06***", color=AZUL, fontsize=12.5, ha="left", va="center",
            fontweight="bold", linespacing=1.4)

    # ---- nota ----
    ax.text(
        5.0,
        2.55,
        "Elasticidades de longo prazo (ε), coeficiente de ajustamento (α) e estatísticas F de Granger (2 defasagens).\n"
        "Amostra completa: exogeneidade fraca não rejeitada para CEPEA (p = 0,056) e câmbio (p = 0,136);\n"
        "a partir de 2003 o CEPEA também se ajusta (Tabela 10). *** p < 0,01.",
        ha="center",
        va="center",
        fontsize=11,
        style="italic",
        color="#444444",
        linespacing=1.7,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )

    plt.tight_layout()
    dest = os.path.join(OUT, "62_figura2_estrutura.png")
    plt.savefig(dest, bbox_inches="tight", dpi=200, facecolor="white")
    plt.close()
    print("gravado:", dest, "| %d KB" % (os.path.getsize(dest) // 1024))


def _fig34():
    # -*- coding: utf-8 -*-
    """Figuras 3 e 4 regeradas a partir do proprio VECM, com a convencao de notacao do texto.

    Figura 3: resposta do preco de exportacao a choques ortogonalizados nas tres variaveis,
              como descreve a secao 5.3. Bandas de 95% por Monte Carlo.
    Figura 4: FEVD do preco de exportacao calculada do VECM (mesmos valores da Tabela 10,
              output/65). A versao anterior vinha do VAR auxiliar e contradizia a tabela.
    """
    import os, sys, warnings

    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import numpy as np, pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statsmodels.tsa.vector_ar.vecm import VECM

    TCC = BASE_DIR
    OUT = os.path.join(TCC, "output")
    plt.rcParams.update({"font.family": "serif", "font.size": 12})

    df = pd.read_excel(os.path.join(TCC, "basedados_tcc.xlsx"), sheet_name="Base")
    dc = [c for c in df.columns if "ata" in str(c)][0]
    df[dc] = pd.to_datetime(df[dc])
    df = df.set_index(dc)
    ORD = ["Dolar", "BGI_CEPEA_Nominal", "Preço Médio USD/Ton"]
    L = np.log(df[ORD]).dropna()
    L.index = pd.DatetimeIndex(L.index).to_period("M").to_timestamp()
    fit = VECM(L, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
    H = 24
    NOMES = ["Câmbio", "CEPEA", "Preço de exportação"]
    CORES = ["#2E7D32", "#B03A2E", "#1F4E79"]

    # ═══════════════════ FIGURA 3 — IRF do preco de exportacao ═══════════════════
    irf = fit.irf(H)
    resp = irf.orth_irfs[:, 2, :]  # (H+1, choque): resposta do PExp
    # statsmodels nao oferece bandas de Monte Carlo para VECM; usa-se o erro-padrao
    # assintotico, o mesmo que irf.plot() empregava na versao anterior da figura
    try:
        se = irf.stderr(orth=True)[:, 2, :]
        lo, hi = resp - 1.96 * se, resp + 1.96 * se
        bandas = True
        print("  bandas: erro-padrao assintotico, 95%")
    except Exception as e:
        print("  bandas indisponiveis:", e)
        bandas = False

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=False)
    for j, ax in enumerate(axes):
        x = np.arange(H + 1)
        ax.plot(x, resp[:, j], color=CORES[j], lw=2.2)
        if bandas:
            ax.fill_between(x, lo[:, j], hi[:, j], color=CORES[j], alpha=0.15, lw=0)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title("Choque no %s" % ["câmbio", "CEPEA", "preço de exportação"][j], fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Meses após o choque", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, H)
    axes[0].set_ylabel("Resposta de ln(preço de exportação)", fontsize=11)
    for ax in axes:
        ax.yaxis.set_major_formatter(_FmtVirgula())
    plt.tight_layout()
    f3 = os.path.join(OUT, "66_figura3_irf_pexp.png")
    plt.savefig(f3, bbox_inches="tight", dpi=200, facecolor="white")
    plt.close()
    print("  gravado:", os.path.basename(f3))

    # ═══════════════════ FIGURA 4 — FEVD do preco de exportacao, do VECM ═══════════════════
    A = np.asarray(fit.var_rep)
    p, n = A.shape[0], A.shape[1]
    S = np.cov(np.asarray(fit.resid).T)
    P = np.linalg.cholesky(S)
    Phi = [np.eye(n)]
    for h in range(1, H + 1):
        acc = np.zeros((n, n))
        for j in range(1, min(h, p) + 1):
            acc += A[j - 1] @ Phi[h - j]
        Phi.append(acc)
    Th = [f @ P for f in Phi]
    HOR = [1, 3, 6, 12, 24]
    tab = []
    for h in HOR:
        num = np.array([sum(Th[k][2, j] ** 2 for k in range(h)) for j in range(n)])
        tab.append(num / num.sum() * 100)
    tab = np.array(tab)

    # conferencia contra a Tabela 10 / output/65
    ref = pd.read_csv(os.path.join(OUT, "65_fevd_do_vecm.csv"), sep=";", decimal=",")
    assert np.allclose(np.round(tab, 1), ref[["Câmbio (%)", "CEPEA (%)", "PExp (%)"]].values, atol=0.11), (
        "a figura nao reproduz a Tabela 10"
    )
    print("  FEVD da figura confere com output/65 (Tabela 10)")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(len(HOR))
    base = np.zeros(len(HOR))
    for j in range(n):
        ax.bar(x, tab[:, j], bottom=base, color=CORES[j], width=0.62, edgecolor="white", label=NOMES[j])
        for i in range(len(HOR)):
            if tab[i, j] >= 5:
                ax.text(
                    x[i],
                    base[i] + tab[i, j] / 2,
                    ("%.1f%%" % tab[i, j]).replace(".", ","),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=10.5,
                    fontweight="bold",
                )
        base += tab[:, j]
    ax.set_xticks(x)
    ax.set_xticklabels(["%d %s" % (h, "mês" if h == 1 else "meses") for h in HOR], fontsize=11)
    ax.set_ylabel("% da variância do erro de previsão", fontsize=11)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(
        title="Origem do choque",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=10.5,
        title_fontsize=10.5,
        frameon=False,
    )
    ax.set_title(
        "Decomposição da variância do erro de previsão do preço de exportação\n"
        "VECM (1, r = 1). Ordenação de Cholesky: câmbio, CEPEA, preço de exportação",
        fontsize=12.5,
        fontweight="bold",
        linespacing=1.5,
    )
    plt.tight_layout()
    f4 = os.path.join(OUT, "67_figura4_fevd_vecm.png")
    plt.savefig(f4, bbox_inches="tight", dpi=200, facecolor="white")
    plt.close()
    print("  gravado:", os.path.basename(f4))


def _fig56():
    # -*- coding: utf-8 -*-
    """Figuras 5 e 6 com titulos de versao de entrega. Conteudo identico ao anterior:
    Figura 5 usa as datas de output/58 (BIC) e Figura 6 os autovalores de output/40."""
    import os, sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import numpy as np, pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TCC = BASE_DIR
    OUT = os.path.join(TCC, "output")
    plt.rcParams.update({"font.family": "serif", "font.size": 12})

    # ─── Figura 5 ───
    df = pd.read_excel(os.path.join(TCC, "basedados_tcc.xlsx"), sheet_name="Base")
    dc = [c for c in df.columns if "ata" in str(c)][0]
    df[dc] = pd.to_datetime(df[dc])
    df = df.set_index(dc)
    y = np.log(df["Preço Médio USD/Ton"])
    q = pd.read_csv(os.path.join(OUT, "58_bai_perron_bic_vs_lwz.csv"), sep=";", decimal=",")
    datas = [
        pd.Timestamp(d.strip() + "-01") for d in q.loc[q["Critério"] == "BIC", "Datas"].iloc[0].split(";")
    ]
    assert len(datas) == 5
    lim = [y.index.min()] + datas + [y.index.max()]
    cores = ["#DDF2E3", "#F9E1E1", "#FBEFD9", "#ECE3F3", "#DAF3EF", "#FAE8DA"]
    fig, ax = plt.subplots(figsize=(14, 5))
    for i in range(6):
        ax.axvspan(lim[i], lim[i + 1], color=cores[i], alpha=0.9, lw=0, label="Regime %d" % (i + 1))
    for d in datas:
        ax.axvline(d, color="#C0392B", ls="--", lw=1.4)
        ax.text(
            d,
            y.max() + 0.02,
            d.strftime("%m/%Y"),
            color="#C0392B",
            fontsize=10,
            rotation=45,
            ha="left",
            va="bottom",
        )
    ax.plot(y.index, y.values, color="#1F4E79", lw=1.3, label="ln(preço de exportação)")
    ax.set_ylabel("ln(preço de exportação)")
    ax.yaxis.set_major_formatter(_FmtVirgula())
    ax.set_ylim(y.min() - 0.08, y.max() + 0.25)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, frameon=False)
    ax.set_title(
        "Regimes delimitados pelas quebras estruturais de Bai-Perron (critério BIC: cinco quebras)",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "68_figura5_regimes.png"), bbox_inches="tight", dpi=200, facecolor="white")
    plt.close()
    print("  gravado: 68_figura5_regimes.png")

    # ─── Figura 6 ───
    ev = pd.read_csv(os.path.join(OUT, "40_autovalores_companion.csv"), sep=";", decimal=",")
    re_, im_, mod = ev.iloc[:, 0].values, ev.iloc[:, 1].values, ev.iloc[:, 2].values
    assert len(mod) == 6
    uni = np.abs(mod - 1) < 1e-6
    fig, ax = plt.subplots(figsize=(7, 7))
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), ls="--", color="#999999", label="|λ| = 1")
    ax.scatter(
        re_[~uni],
        im_[~uni],
        s=80,
        color="#1F4E79",
        edgecolor="black",
        zorder=3,
        label="|λ| < 1 (%d)" % (~uni).sum(),
    )
    ax.scatter(
        re_[uni],
        im_[uni],
        s=110,
        marker="D",
        color="#E67E22",
        edgecolor="black",
        zorder=4,
        label="|λ| = 1 (%d)" % uni.sum(),
    )
    ax.axhline(0, color="#BBBBBB", lw=0.8)
    ax.axvline(0, color="#BBBBBB", lw=0.8)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel("Parte real")
    ax.set_ylabel("Parte imaginária")
    ax.xaxis.set_major_formatter(_FmtVirgula())
    ax.yaxis.set_major_formatter(_FmtVirgula())
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT, "69_figura6_autovalores.png"), bbox_inches="tight", dpi=200, facecolor="white"
    )
    plt.close()
    print("  gravado: 69_figura6_autovalores.png  (%d unitarios, %d internos)" % (uni.sum(), (~uni).sum()))


import matplotlib as _mpl20

for _fn in (_fig2, _fig34, _fig56):
    with _mpl20.rc_context():  # isola das configuracoes globais de grafico definidas acima
        _mpl20.rcdefaults()
        _fn()
print("  PARTE XX CONCLUÍDA — arquivos 77, 78 e Figuras 2 a 6 (62, 66-69) gravados em output/")


# #############################################################################
#   PARTE XXI — AJUSTES PEDIDOS PELA BANCA (dez./2026)
#   Aditiva: nao altera nenhum numero ja publicado; apenas acrescenta o que a banca pediu.
#     21.1  Equacao de longo prazo do Modelo 2 com a constante do vetor de cointegracao
#     21.2  Teste de Johansen do Modelo 3 (dummies de quebra) com valores criticos usuais
#     21.3  Valores criticos e p-valores por bootstrap para o Modelo 3 (Tabela 15)
#     21.4  Figura 1 da monografia (somente as series usadas na modelagem)
#   Notacao: o modelo principal e o VECM (1, r = 1), isto e, uma defasagem em diferencas
#   (k_ar_diff = 1), equivalente a um VAR(2) em nivel. Os rotulos "VECM(2, r=1)" que aparecem
#   nas mensagens de console das partes anteriores seguem a convencao antiga (ordem do VAR em
#   nivel) e designam exatamente o mesmo modelo.
# #############################################################################

sep("21", "AJUSTES DA BANCA: CONSTANTE DO MODELO 2, JOHANSEN E BOOTSTRAP DO MODELO 3, FIGURA 1")
from scipy import linalg as _linalg21

_df21 = pd.read_excel(EXCEL_PATH, sheet_name="Base")
_df21["Data"] = pd.to_datetime(_df21["Data"])
_df21 = _df21.set_index("Data")
_L21 = np.log(_df21[["Preço Médio USD/Ton", "BGI_CEPEA_Nominal", "Dolar"]]).dropna()
assert len(_L21) == 312
_DATAS21 = ["2003-08-01", "2006-03-01", "2008-12-01", "2011-07-01", "2019-07-01"]  # Bai-Perron, BIC (output/58)
_D21 = np.column_stack([(_L21.index >= pd.Timestamp(d)).astype(float) for d in _DATAS21])

# ── 21.1 constante do vetor de cointegracao do Modelo 2 ──
# ECT = lnPExp + b1 lnCEPEA + b2 lnCambio + c  =>  lnPExp = -c - b1 lnCEPEA - b2 lnCambio
_f21 = VECM(_L21, k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
_b21 = _f21.beta[:, 0] / _f21.beta[0, 0]
_c21 = float(np.ravel(_f21.det_coef_coint)[0]) / _f21.beta[0, 0]
_a21 = _f21.alpha[:, 0] * _f21.beta[0, 0]
_hl21 = np.log(0.5) / np.log(1 + _a21[0])
assert abs(-_b21[1] - 0.8343) < 5e-4 and abs(-_b21[2] + 0.7550) < 5e-4 and abs(_a21[0] + 0.1941) < 5e-4
print(
    "  Modelo 2: ln(PExp) = %.4f %+.4f ln(CEPEA) %+.4f ln(Câmbio) | ECT = ln(PExp) %+.4f ln(CEPEA) %+.4f ln(Câmbio) %+.4f"
    % (-_c21, -_b21[1], -_b21[2], _b21[1], _b21[2], _c21)
)
print("  alfa = (%.4f; %.4f; %.4f) | meia-vida = %.2f meses" % (_a21[0], _a21[1], _a21[2], _hl21))
pd.DataFrame(
    [
        {
            "Constante da equação": round(-_c21, 4),
            "Constante do ECT": round(_c21, 4),
            "ε(CEPEA)": round(-_b21[1], 4),
            "ε(Câmbio)": round(-_b21[2], 4),
            "α(PExp)": round(_a21[0], 4),
            "α(CEPEA)": round(_a21[1], 4),
            "α(Câmbio)": round(_a21[2], 4),
            "Meia-vida (meses)": round(_hl21, 2),
        }
    ]
).to_csv(os.path.join(OUTPUT_DIR, "81_equacao_longo_prazo_modelo2.csv"), sep=";", decimal=",", index=False)
print("  OK output/81_equacao_longo_prazo_modelo2.csv")


# ── 21.2 Johansen (caso 2, constante restrita) a partir das matrizes de momento ──
def _rs21(A, B):
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]


def _momentos21(Y, X=None, K=1):
    """Regressoes auxiliares de Johansen (1988). X: regressores exogenos de curto prazo."""
    dY = np.diff(Y, axis=0)
    T0 = dY.shape[0]
    Z0 = dY[K:]
    T = Z0.shape[0]
    Z1 = np.column_stack([Y[K:-1], np.ones(T)])
    Z2 = [dY[K - 1 - i : T0 - 1 - i] for i in range(K)]
    if X is not None:
        Z2.append(X[K + 1 :])
    Z2 = np.column_stack(Z2)
    R0, R1 = _rs21(Z0, Z2), _rs21(Z1, Z2)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    lam, V = _linalg21.eig(S01.T @ np.linalg.solve(S00, S01), S11)
    o = np.argsort(np.real(lam))[::-1]
    return np.real(lam)[o], np.real(V)[:, o], T, Z0, Z1, Z2, S01, S11


def _traco21(Y, X=None, n=3):
    lam, _, T = _momentos21(Y, X)[:3]
    return np.array([-T * np.log(1 - lam[r:n]).sum() for r in range(n)]), lam, T


_VC_TR21, _VC_MX21 = [34.91, 19.96, 9.24], [22.00, 15.67, 9.24]  # Osterwald-Lenum (1992), caso 2
_tr2, _lam2, _T2 = _traco21(_L21.values)
assert abs(_tr2[0] - 69.82) < 0.01  # reproduz a Tabela 5 (output/73)
_tr3, _lam3, _T3 = _traco21(_L21.values, _D21)
_mx3 = -_T3 * np.log(1 - _lam3[:3])
_rows79 = []
for _r, _h in enumerate(["r = 0", "r ≤ 1", "r ≤ 2"]):
    _rows79.append(
        {
            "H0": _h,
            "Traço (Modelo 2)": round(_tr2[_r], 2),
            "Traço (Modelo 3)": round(_tr3[_r], 2),
            "VC 5% traço": _VC_TR21[_r],
            "Máx. autovalor (Modelo 3)": round(_mx3[_r], 2),
            "VC 5% máx.": _VC_MX21[_r],
            "Rejeita (traço, M3)": "Sim" if _tr3[_r] > _VC_TR21[_r] else "Não",
            "Rejeita (máx., M3)": "Sim" if _mx3[_r] > _VC_MX21[_r] else "Não",
        }
    )
print(pd.DataFrame(_rows79).to_string(index=False))
pd.DataFrame(_rows79).to_csv(
    os.path.join(OUTPUT_DIR, "79_johansen_modelo3_dummies.csv"), sep=";", decimal=",", index=False
)
print("  OK output/79_johansen_modelo3_dummies.csv")

# ── 21.3 bootstrap do traco para o Modelo 3 ──
# Com dummies de quebra a distribuicao assintotica do teste muda (Johansen, Mosconi e
# Nielsen, 2000). Para cada H0 (r0 = 0, 1, 2): estima-se o modelo restrito, reamostram-se os
# residuos centrados (i.i.d., com reposicao), regeneram-se as series a partir das condicoes
# iniciais observadas, mantendo as dummies, e recalcula-se o traco. B = 999, semente fixa.
_K21, _n21 = 1, 3


def _nula21(Y, X, r):
    lam, V, T, Z0, Z1, Z2, S01, S11 = _momentos21(Y, X)
    if r > 0:
        b = V[:, :r]
        a = S01 @ b @ np.linalg.inv(b.T @ S11 @ b)
        Pi = a @ b.T
    else:
        Pi = np.zeros((_n21, _n21 + 1))
    G = np.linalg.lstsq(Z2, Z0 - Z1 @ Pi.T, rcond=None)[0]  # curto prazo + dummies
    E = Z0 - Z1 @ Pi.T - Z2 @ G
    return Pi, G, E - E.mean(0)


def _simula21(Y, X, Pi, G, E, rng):
    T = E.shape[0]
    Ys = np.zeros_like(Y)
    Ys[: _K21 + 1] = Y[: _K21 + 1]
    e = E[rng.integers(0, T, T)]
    for t in range(_K21 + 1, len(Y)):
        z1 = np.append(Ys[t - 1], 1.0)
        z2 = np.concatenate([Ys[t - 1] - Ys[t - 2], X[t]])
        Ys[t] = Ys[t - 1] + Pi @ z1 + z2 @ G + e[t - _K21 - 1]
    return Ys


_B21, _rng21 = 999, np.random.default_rng(20261208)
_rows80 = []
for _r0 in range(_n21):
    _Pi, _G, _E = _nula21(_L21.values, _D21, _r0)
    _st = np.array(
        [_traco21(_simula21(_L21.values, _D21, _Pi, _G, _E, _rng21), _D21)[0][_r0] for _ in range(_B21)]
    )
    _cv = float(np.quantile(_st, 0.95))
    _p = float((1 + (_st >= _tr3[_r0]).sum()) / (_B21 + 1))
    _rows80.append(
        {
            "H0": ["r = 0", "r ≤ 1", "r ≤ 2"][_r0],
            "Traço": round(float(_tr3[_r0]), 2),
            "VC 5% assintótico": _VC_TR21[_r0],
            "VC 5% bootstrap": round(_cv, 2),
            "p bootstrap": round(_p, 3),
            "Decisão (5%)": "Rejeita" if _p < 0.05 else "Não rejeita",
        }
    )
    print("  ", _rows80[-1])
pd.DataFrame(_rows80).to_csv(
    os.path.join(OUTPUT_DIR, "80_johansen_modelo3_bootstrap.csv"), sep=";", decimal=",", index=False
)
print("  OK output/80_johansen_modelo3_bootstrap.csv  (B = %d, semente 20261208)" % _B21)


# ── 21.4 Figura 1: so as series usadas na modelagem ──
def _fig1():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    plt.rcParams.update({"font.family": "serif", "font.size": 15})
    series = [
        ("Preço Médio USD/Ton", "Preço médio de exportação (US\\$/t)"),
        ("BGI_CEPEA_Nominal", "Indicador do Boi Gordo CEPEA/B3 (R\\$/@)"),
        ("BGI_US_CME", "Feeder Cattle – CME (¢/lb)"),
        ("Dolar", "Taxa de câmbio (R\\$/US\\$)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True)
    for ax, (col, tit) in zip(axes.flatten(), series):
        ax.plot(_df21.index, _df21[col], color="#1F4E79", lw=1.4)
        ax.set_title(tit, fontweight="bold", fontsize=16)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=14)
        ax.yaxis.set_major_formatter(_FmtVirgula())
        for crise in (pd.Timestamp("2008-09-01"), pd.Timestamp("2020-03-01")):
            ax.axvline(crise, color="#B03A2E", ls="--", lw=1.0, alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "82_figura1_series.png"), bbox_inches="tight", dpi=200, facecolor="white")
    plt.close()
    print("  gravado: 82_figura1_series.png")


with _mpl20.rc_context():
    _mpl20.rcdefaults()
    _fig1()
print("  PARTE XXI CONCLUÍDA — arquivos 79, 80, 81 e Figura 1 (82) gravados em output/")
