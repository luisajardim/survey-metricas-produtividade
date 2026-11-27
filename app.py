"""
Dashboard — Survey: Uso e utilidade percebida de métricas de produtividade
em equipes de desenvolvimento de software.

Medição e Experimentação em Engenharia de Software · PUC Minas · 2º/2026

Todo o conteúdo é calculado a partir da exportação bruta do Google Forms
(data/respostas_brutas.csv). Nenhum gráfico é imagem pronta.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="Survey · Métricas de produtividade",
    page_icon="📊",
    layout="wide",
)

BASE = Path(__file__).parent
def _find(name: str) -> Path:
    """Aceita os CSV em data/ ou na raiz do repositório."""
    for p in (BASE / "data" / name, BASE / name):
        if p.exists():
            return p
    return BASE / "data" / name


RAW_PATH = _find("respostas_brutas.csv")
CODES_PATH = _find("codificacao_abertas.csv")

# ---------------------------------------------------------------------------
# Paleta (validada para daltonismo) e constantes
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
LIKERT_COLORS = {
    1: "#c93a3b",  # Discordo totalmente
    2: "#f29a9a",  # Discordo
    3: "#cfcfcf",  # Neutro
    4: "#84b9f3",  # Concordo
    5: "#1b64be",  # Concordo totalmente
}
LIKERT_LABELS = {
    1: "Discordo totalmente",
    2: "Discordo",
    3: "Nem concordo nem discordo",
    4: "Concordo",
    5: "Concordo totalmente",
}
Z95 = 1.96
ALPHA = 0.05

INDICADORES = {
    "P6_tarefas": "Tarefas concluídas",
    "P6_prazos": "Prazos de entrega",
    "P6_cycle": "Cycle time",
    "P6_lead": "Lead time",
    "P6_velocidade": "Velocidade da sprint",
    "P6_deploy": "Frequência de deploy",
    "P6_commits": "Commits",
    "P6_outro": "Outro indicador",
}
ITENS_UTIL = {
    "P8": "P8 · Acompanhar o andamento",
    "P9": "P9 · Planejar próximas atividades",
    "P10": "P10 · Identificar dificuldades",
    "P11": "P11 · Decidir o que melhorar",
    "P12": "P12 · Avaliar evolução vs. plano",
}
EXP_ORDER = [
    "Menos de 1 ano",
    "De 1 a menos de 3 anos",
    "De 3 a menos de 5 anos",
    "5 anos ou mais",
]
FREQ_MAP = {
    "Nunca": 0,
    "Raramente (menos de uma vez por mês)": 1,
    "Mensalmente": 2,
    "Semanalmente": 3,
    "Diariamente ou quase diariamente": 4,
}
FREQ_ORDER = list(FREQ_MAP.keys()) + ["Não sei"]
PORTE_ORDER = ["1 a 49 pessoas", "50 a 249 pessoas", "250 pessoas ou mais"]

CODEBOOK = {
    "U1": ("Utilidade", "Visibilidade / acompanhamento do progresso"),
    "U2": ("Utilidade", "Planejamento e estimativa de prazos"),
    "U3": ("Utilidade", "Identificar gargalos e impedimentos"),
    "U4": ("Utilidade", "Orientar melhoria e gerar ação"),
    "U5": ("Utilidade", "Distribuir demandas / conhecer o time"),
    "L1": ("Limitação", "Ignoram contexto ou não refletem a realidade"),
    "L2": ("Limitação", "Uso punitivo (buscar culpados, cortes)"),
    "L3": ("Limitação", "Dados mal alimentados ou mal interpretados"),
    "L4": ("Limitação", "Dependem de acompanhamento e ritos constantes"),
}
CODEBOOK_OUTRO = {
    "IA": "Uso / fluência em IA",
    "QUAL": "Testes e performance do código",
    "INC": "Incidentes e confiabilidade (tickets, MTBF)",
    "NENHUM": "Respondeu que não há outro",
}


# ---------------------------------------------------------------------------
# Carga e limpeza
# ---------------------------------------------------------------------------
def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mapeia os enunciados longos do Forms para códigos curtos (por prefixo)."""
    mapping = {}
    p6_keys = {
        "Tarefas concluídas": "P6_tarefas",
        "Prazos de entrega": "P6_prazos",
        "cycle time": "P6_cycle",
        "lead time": "P6_lead",
        "Velocidade da sprint": "P6_velocidade",
        "Frequência de deploy": "P6_deploy",
        "Commits": "P6_commits",
        "Outro indicador": "P6_outro",
    }
    for col in df.columns:
        if col.startswith("Carimbo"):
            mapping[col] = "carimbo"
        elif col.startswith("P6a."):
            mapping[col] = "P6a"
        elif col.startswith("P6."):
            for k, v in p6_keys.items():
                if k in col:
                    mapping[col] = v
        else:
            code = col.split(".")[0].strip()
            if code.startswith("P") and code[1:].isdigit():
                mapping[col] = code
    return df.rename(columns=mapping)


def parse_likert(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.extract(r"^(\d)")[0], errors="coerce")


def parse_timestamp(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.replace(r"\s*GMT-3$", "", regex=True)
    return pd.to_datetime(s, format="%Y/%m/%d %I:%M:%S %p", errors="coerce")


@st.cache_data
def load(raw_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(io.BytesIO(raw_bytes))
    df = rename_columns(raw.copy())
    df["carimbo_raw"] = df["carimbo"]
    df["data_hora"] = parse_timestamp(df["carimbo"])
    df["id"] = [f"R{i + 1:02d}" for i in range(len(df))]

    for item in list(ITENS_UTIL) + ["P13"]:
        df[item + "_n"] = parse_likert(df[item])

    # --- Regras de descarte, na ordem do protocolo -----------------------
    df["motivo_descarte"] = ""
    rules = [
        ("Não aceitou o TCLE (P1)", df["P1"].ne("Sim")),
        ("Não elegível: <18, fora do Brasil ou colega da turma (P2)", df["P2"].ne("Sim")),
        ("Falhou na pergunta de atenção (P13 ≠ 4)", df["P13_n"].ne(4)),
    ]
    answer_cols = [c for c in df.columns if c.startswith("P") and not c.endswith("_n")]
    dup = df.duplicated(subset=answer_cols, keep="first")
    rules.append(("Resposta duplicada (todas as respostas idênticas)", dup))
    for motivo, mask in rules:
        free = df["motivo_descarte"].eq("")
        df.loc[mask & free, "motivo_descarte"] = motivo
    df["valida"] = df["motivo_descarte"].eq("")

    # --- Variáveis derivadas --------------------------------------------
    for k in INDICADORES:
        df[k + "_sim"] = df[k].eq("Sim").astype(int)
    named = [k for k in INDICADORES if k != "P6_outro"]
    df["n_indicadores"] = df[[k + "_sim" for k in named]].sum(axis=1)
    df["freq_ord"] = df["P7"].map(FREQ_MAP)
    util_cols = [i + "_n" for i in ITENS_UTIL]
    df["bloco_util_completo"] = df[util_cols].notna().all(axis=1)
    df["utilidade"] = df[util_cols].mean(axis=1).where(df["bloco_util_completo"])
    df["exp_bin"] = np.where(
        df["P4"].isin(EXP_ORDER[:2]), "Menos de 3 anos", "3 anos ou mais"
    )

    codes = pd.read_csv(CODES_PATH) if CODES_PATH.exists() else pd.DataFrame(
        columns=["carimbo", "questao", "codigos"]
    )
    return df, codes


# ---------------------------------------------------------------------------
# Estatística
# ---------------------------------------------------------------------------
def margin_of_error(p: float, n: int) -> float:
    if n == 0:
        return float("nan")
    return Z95 * np.sqrt(p * (1 - p) / n)


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + Z95**2 / n
    centre = (p + Z95**2 / (2 * n)) / denom
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def cronbach_alpha(items: pd.DataFrame) -> float:
    items = items.dropna()
    k = items.shape[1]
    if len(items) < 3 or k < 2:
        return float("nan")
    var_items = items.var(axis=0, ddof=1).sum()
    var_total = items.sum(axis=1).var(ddof=1)
    if var_total == 0:
        return float("nan")
    return k / (k - 1) * (1 - var_items / var_total)


def alpha_bootstrap_ci(items: pd.DataFrame, b: int = 2000, seed: int = 42):
    items = items.dropna().to_numpy()
    if len(items) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        sample = pd.DataFrame(items[rng.integers(0, len(items), len(items))])
        a = cronbach_alpha(sample)
        if not np.isnan(a):
            vals.append(a)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def wilcoxon_vs_neutral(x: pd.Series, mu: float = 3.0) -> dict:
    d = (x.dropna() - mu)
    d = d[d != 0]
    n = len(d)
    if n < 5:
        return {"n": n, "stat": np.nan, "p": np.nan, "r": np.nan}
    res = stats.wilcoxon(d, alternative="two-sided")
    ranks = stats.rankdata(np.abs(d))
    w_pos, w_neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    r_rb = (w_pos - w_neg) / (w_pos + w_neg)  # correlação rank-bisserial pareada
    return {"n": len(x.dropna()), "stat": res.statistic, "p": res.pvalue, "r": r_rb}


def mann_whitney(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna(), b.dropna()
    if len(a) < 3 or len(b) < 3:
        return {"U": np.nan, "p": np.nan, "r": np.nan, "n1": len(a), "n2": len(b)}
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    r_rb = 2 * res.statistic / (len(a) * len(b)) - 1  # >0: grupo a maior
    return {"U": res.statistic, "p": res.pvalue, "r": r_rb, "n1": len(a), "n2": len(b)}


def kruskal(groups: list[pd.Series]) -> dict:
    groups = [g.dropna() for g in groups if len(g.dropna()) >= 2]
    n = sum(len(g) for g in groups)
    if len(groups) < 2:
        return {"H": np.nan, "p": np.nan, "eps2": np.nan, "k": len(groups), "n": n}
    try:
        res = stats.kruskal(*groups)
    except ValueError:
        return {"H": np.nan, "p": np.nan, "eps2": np.nan, "k": len(groups), "n": n}
    eps2 = res.statistic / (n - 1)
    return {"H": res.statistic, "p": res.pvalue, "eps2": eps2, "k": len(groups), "n": n}


def spearman(x: pd.Series, y: pd.Series) -> dict:
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 5 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return {"rho": np.nan, "p": np.nan, "n": len(d)}
    res = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return {"rho": res.statistic, "p": res.pvalue, "n": len(d)}


def cochran_q(binary: pd.DataFrame) -> dict:
    x = binary.dropna().to_numpy()
    n, k = x.shape
    if n < 5 or k < 2:
        return {"Q": np.nan, "p": np.nan, "eta2": np.nan, "n": n, "k": k}
    col = x.sum(axis=0)
    row = x.sum(axis=1)
    total = x.sum()
    denom = k * total - (row**2).sum()
    if denom == 0:
        return {"Q": np.nan, "p": np.nan, "eta2": np.nan, "n": n, "k": k}
    q = (k - 1) * (k * (col**2).sum() - total**2) / denom
    p = stats.chi2.sf(q, k - 1)
    eta2 = q / (n * (k - 1))
    return {"Q": q, "p": p, "eta2": eta2, "n": n, "k": k}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = [(k, v) for k, v in pvals.items() if not np.isnan(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    for k, v in pvals.items():
        adj.setdefault(k, np.nan)
    return adj


def magnitude_r(r: float) -> str:
    a = abs(r)
    if np.isnan(a):
        return "—"
    if a < 0.1:
        return "desprezível"
    if a < 0.3:
        return "pequeno"
    if a < 0.5:
        return "médio"
    return "grande"


def magnitude_eps2(e: float) -> str:
    if np.isnan(e):
        return "—"
    if e < 0.01:
        return "desprezível"
    if e < 0.08:
        return "pequeno"
    if e < 0.26:
        return "médio"
    return "grande"


def fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "—"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def fmt(x: float, d: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace(".", ",")


def moe_pp(x: float) -> str:
    return f"±{fmt(x * 100, 1)} p.p."


def pct(x: float, d: int = 1) -> str:
    if np.isnan(x):
        return "—"
    return f"{100 * x:.{d}f}%".replace(".", ",")


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def base_layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=40, b=10),
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#c2c2c2", tickfont_color=INK2)
    fig.update_yaxes(gridcolor=GRID, tickfont_color=INK2)
    return fig


def diverging_likert(d: pd.DataFrame, items: dict[str, str]) -> go.Figure:
    """Barras divergentes centradas no neutro (metade do neutro de cada lado)."""
    rows = []
    for code, label in items.items():
        s = d[code + "_n"].dropna()
        n = len(s)
        shares = {v: (s == v).sum() / n if n else 0 for v in range(1, 6)}
        counts = {v: int((s == v).sum()) for v in range(1, 6)}
        rows.append((label, shares, counts, n))
    rows = rows[::-1]  # primeiro item no topo
    labels = [r[0] for r in rows]
    fig = go.Figure()

    def add(level, side, base_fn, show):
        x = [side * r[1][level] * (0.5 if level == 3 else 1) for r in rows]
        base = [base_fn(r) for r in rows]
        fig.add_trace(
            go.Bar(
                y=labels,
                x=x,
                base=base,
                orientation="h",
                name=LIKERT_LABELS[level],
                marker=dict(color=LIKERT_COLORS[level], line=dict(color="white", width=2)),
                showlegend=show,
                legendgroup=str(level),
                customdata=[[r[2][level], r[1][level] * 100, r[3]] for r in rows],
                hovertemplate=(
                    f"<b>%{{y}}</b><br>{LIKERT_LABELS[level]}: "
                    "%{customdata[0]} de %{customdata[2]} (%{customdata[1]:.1f}%)<extra></extra>"
                ),
            )
        )

    # lado negativo: neutro/2, discordo, discordo totalmente
    add(3, -1, lambda r: 0, False)
    add(2, -1, lambda r: -r[1][3] / 2, True)
    add(1, -1, lambda r: -r[1][3] / 2 - r[1][2], True)
    # lado positivo
    add(3, 1, lambda r: 0, True)
    add(4, 1, lambda r: r[1][3] / 2, True)
    add(5, 1, lambda r: r[1][3] / 2 + r[1][4], True)

    # rótulos: % concordância à direita
    for r in rows:
        agree = r[1][4] + r[1][5]
        right = r[1][3] / 2 + agree
        fig.add_annotation(
            x=right + 0.02, y=r[0], text=f"{agree * 100:.0f}% concordam",
            showarrow=False, xanchor="left", font=dict(color=INK2, size=12),
        )
    fig.update_layout(barmode="overlay", bargap=0.35)
    fig.update_xaxes(
        range=[-0.6, 1.25], tickformat=".0%", zeroline=True, zerolinewidth=1.5,
        tickvals=[-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0],
        ticktext=["50%", "25%", "0", "25%", "50%", "75%", "100%"],
        title_text="← discordância  ·  concordância →",
    )
    # ordem da legenda: 1..5
    fig.data = tuple(sorted(fig.data, key=lambda t: list(LIKERT_LABELS.values()).index(t.name)))
    base_layout(fig, height=90 + 60 * len(rows),
                legend=dict(orientation="h", y=1.12, x=0, traceorder="normal"))
    return fig


def proportion_bars(df_prop: pd.DataFrame) -> go.Figure:
    d = df_prop.sort_values("p")
    fig = go.Figure(
        go.Bar(
            y=d["indicador"], x=d["p"], orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            error_x=dict(
                type="data", symmetric=False,
                array=d["ci_hi"] - d["p"], arrayminus=d["p"] - d["ci_lo"],
                color=INK2, thickness=1.2, width=4,
            ),
            customdata=np.stack([d["k"], d["n"], d["moe"] * 100, d["ci_lo"] * 100, d["ci_hi"] * 100], axis=1),
            hovertemplate=(
                "<b>%{y}</b><br>%{customdata[0]} de %{customdata[1]} (%{x:.1%})"
                "<br>Margem de erro: ±%{customdata[2]:.1f} p.p."
                "<br>IC95% Wilson: %{customdata[3]:.1f}% – %{customdata[4]:.1f}%<extra></extra>"
            ),
            text=[f"{v:.0%}" for v in d["p"]], textposition="inside", insidetextanchor="start",
            textfont=dict(color="white"),
        )
    )
    fig.update_xaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_layout(bargap=0.45)
    return base_layout(fig, height=60 + 42 * len(d), showlegend=False)


def box_by_group(d: pd.DataFrame, group: str, order: list[str], y: str = "utilidade") -> go.Figure:
    fig = go.Figure()
    for g in order:
        s = d.loc[d[group] == g, y].dropna()
        if s.empty:
            continue
        fig.add_trace(
            go.Box(
                y=s, name=f"{g}<br>(n={len(s)})", boxpoints="all", jitter=0.4,
                pointpos=0, marker=dict(color=BLUE, size=8, opacity=0.6,
                                        line=dict(color="white", width=1)),
                line=dict(color=INK2, width=1.5), fillcolor="rgba(37,125,224,0.12)",
                hovertemplate="Utilidade: %{y:.2f}<extra></extra>",
            )
        )
    fig.add_hline(y=3, line_dash="dot", line_color=INK2,
                  annotation_text="neutro (3)", annotation_position="bottom right")
    fig.update_yaxes(range=[0.8, 5.3], title_text="Utilidade percebida (média P8–P12)")
    return base_layout(fig, height=380, showlegend=False)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.sidebar.title("📊 Survey · Métricas")
st.sidebar.caption("Uso e utilidade percebida de métricas de produtividade em equipes de software")

upload = st.sidebar.file_uploader(
    "Substituir dados (exportação CSV do Forms)", type="csv",
    help="Por padrão o painel lê data/respostas_brutas.csv. Envie uma exportação mais recente para recalcular tudo.",
)
raw_bytes = upload.getvalue() if upload else RAW_PATH.read_bytes()
df_all, codes = load(raw_bytes)
valid_all = df_all[df_all["valida"]].copy()

PAGES = [
    "1 · Perfil da amostra",
    "2 · Itens Likert",
    "3 · Questões de pesquisa",
    "4 · Confiabilidade",
    "5 · Respostas abertas",
    "6 · Metodologia e desvios",
    "7 · Evidências da coleta",
]
page = st.sidebar.radio("Página", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.subheader("Filtros por segmento")
f_exp = st.sidebar.multiselect("Tempo de experiência", EXP_ORDER, default=EXP_ORDER)
funcoes = sorted(valid_all["P3"].dropna().unique())
f_fun = st.sidebar.multiselect("Função principal", funcoes, default=funcoes)
f_por = st.sidebar.multiselect("Porte da organização", PORTE_ORDER, default=PORTE_ORDER)
freqs = [f for f in FREQ_ORDER if f in valid_all["P7"].unique()]
f_freq = st.sidebar.multiselect("Frequência de acompanhamento", freqs, default=freqs)

mask = (
    valid_all["P4"].isin(f_exp)
    & valid_all["P3"].isin(f_fun)
    & valid_all["P5"].isin(f_por)
    & valid_all["P7"].isin(f_freq)
)
V = valid_all[mask].copy()
U = V[V["bloco_util_completo"]].copy()
filtered = len(V) < len(valid_all)
if filtered:
    st.sidebar.warning(f"Filtro ativo: {len(V)} de {len(valid_all)} respostas válidas.")
st.sidebar.caption("Os filtros valem para as páginas 1 a 5. Margens de erro e testes são recalculados para o subconjunto.")

# ---------------------------------------------------------------------------
# Cálculo das questões de pesquisa (no subconjunto filtrado)
# ---------------------------------------------------------------------------
def compute_rqs(V: pd.DataFrame, U: pd.DataFrame) -> dict:
    out = {}
    n = len(V)
    prop_rows = []
    for k, label in INDICADORES.items():
        kk = int(V[k + "_sim"].sum())
        p = kk / n if n else np.nan
        lo, hi = wilson_ci(kk, n)
        prop_rows.append(dict(indicador=label, k=kk, n=n, p=p, moe=margin_of_error(p, n), ci_lo=lo, ci_hi=hi))
    out["props"] = pd.DataFrame(prop_rows)
    named = [k + "_sim" for k in INDICADORES if k != "P6_outro"]
    out["cochran"] = cochran_q(V[named])

    out["wilcoxon"] = wilcoxon_vs_neutral(U["utilidade"])
    agree = (U["utilidade"] >= 4).mean() if len(U) else np.nan
    out["agree"] = agree
    out["agree_moe"] = margin_of_error(agree, len(U))
    out["agree_ci"] = wilson_ci(int((U["utilidade"] >= 4).sum()), len(U))

    out["kw"] = kruskal([U.loc[U["P4"] == g, "utilidade"] for g in EXP_ORDER])
    out["mw"] = mann_whitney(
        U.loc[U["exp_bin"] == "3 anos ou mais", "utilidade"],
        U.loc[U["exp_bin"] == "Menos de 3 anos", "utilidade"],
    )
    out["sp_freq"] = spearman(U["freq_ord"], U["utilidade"])
    out["sp_nind"] = spearman(U["n_indicadores"], U["utilidade"])

    raw_p = {
        "QP1 · Cochran Q": out["cochran"]["p"],
        "QP2 · Wilcoxon (vs. 3)": out["wilcoxon"]["p"],
        "QP3 · Kruskal-Wallis": out["kw"]["p"],
        "QP3 · Mann-Whitney": out["mw"]["p"],
        "QP4 · Spearman (frequência)": out["sp_freq"]["p"],
        "QP4 · Spearman (nº indicadores)": out["sp_nind"]["p"],
    }
    out["raw_p"] = raw_p
    out["holm"] = holm(raw_p)
    return out


R = compute_rqs(V, U)


def worst_moe(n: int) -> float:
    return margin_of_error(0.5, n)


def result_card(title: str, test: str, stat: str, p: float, p_adj: float, effect: str,
                moe: str, conclusion: str):
    sig = (not np.isnan(p_adj)) and p_adj < ALPHA
    with st.container(border=True):
        st.markdown(f"**{title}**")
        cells = [
            ("Teste", test), ("Estatística", stat), ("p-valor", fmt_p(p)),
            ("p ajustado (Holm)", fmt_p(p_adj) + (" ✅ significativo" if sig else " · não significativo")),
            ("Tamanho de efeito", effect),
        ]
        c = st.columns([1, 1.2, 0.7, 1.3, 1.4])
        for col, (lab, val) in zip(c, cells):
            col.markdown(f"<div style='color:{INK2};font-size:0.8rem'>{lab}</div>"
                         f"<div style='font-size:1.05rem;font-weight:600'>{val}</div>",
                         unsafe_allow_html=True)
        st.caption(f"Margem de erro: {moe}")
        st.markdown(conclusion)


# ===========================================================================
# PÁGINA 1 — Perfil da amostra
# ===========================================================================
if page == PAGES[0]:
    st.title("Perfil da amostra")
    st.caption("Uso e utilidade percebida de métricas de produtividade em equipes de desenvolvimento de software")

    n_rec = len(df_all)
    n_desc = int((~df_all["valida"]).sum())
    n_val = len(valid_all)
    n_util = int(valid_all["bloco_util_completo"].sum())
    c = st.columns(5)
    c[0].metric("Respostas recebidas", n_rec)
    c[1].metric("Descartadas", n_desc)
    c[2].metric("Válidas", n_val)
    c[3].metric("Com bloco de utilidade completo", n_util,
                help="Quem respondeu 'Nunca' ou 'Não sei' em P7 não viu o bloco P8–P12.")
    c[4].metric("Margem de erro (pior caso, n válidas)", moe_pp(worst_moe(n_val)))

    st.subheader("Respostas descartadas e motivo")
    desc = df_all[~df_all["valida"]][["id", "data_hora", "motivo_descarte"]]
    if desc.empty:
        st.success("Nenhuma resposta descartada.")
    else:
        st.dataframe(
            desc.rename(columns={"id": "Resposta", "data_hora": "Data/hora", "motivo_descarte": "Motivo"}),
            hide_index=True, width="stretch",
        )
    with st.expander("Regras de limpeza aplicadas (na ordem)"):
        st.markdown(
            "1. **TCLE** — P1 diferente de “Sim” → descarte.\n"
            "2. **Elegibilidade** — P2 diferente de “Sim” (menor de 18, fora do Brasil ou colega da turma) → descarte.\n"
            "3. **Atenção** — P13 diferente de “4 — Concordo” → descarte (resposta descuidada ou automática).\n"
            "4. **Duplicatas** — todas as respostas idênticas a uma anterior → descarte.\n\n"
            "**Não é descarte:** quem respondeu “Nunca” ou “Não sei” em P7 pulou o bloco P8–P12 por "
            "lógica de ramificação. Essas respostas entram na QP1 (uso), mas não nas análises de utilidade."
        )
        breakdown = (df_all.assign(m=df_all["motivo_descarte"].replace("", "Válida"))
                     .groupby("m").size().rename("Respostas").reset_index()
                     .rename(columns={"m": "Situação"}))
        st.dataframe(breakdown, hide_index=True)

    st.subheader(f"Composição da amostra válida{' (filtrada)' if filtered else ''} · n = {len(V)}")

    def profile_bar(col, order, title):
        counts = V[col].value_counts().reindex([o for o in order if o in V[col].unique()]).fillna(0)
        fig = go.Figure(go.Bar(
            x=counts.values, y=counts.index, orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            text=[f"{int(v)} ({v / max(len(V), 1):.0%})" for v in counts.values],
            textposition="outside", textfont=dict(color=INK2),
            hovertemplate="%{y}: %{x}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, counts.max() * 1.35 if len(counts) else 1])
        base_layout(fig, height=70 + 40 * len(counts), title=dict(text=title, font_size=14))
        st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        profile_bar("P4", EXP_ORDER, "Tempo de experiência (P4)")
        profile_bar("P5", PORTE_ORDER, "Porte da organização (P5)")
    with b:
        profile_bar("P3", V["P3"].value_counts().index.tolist(), "Função principal (P3)")
        profile_bar("P7", FREQ_ORDER, "Frequência de acompanhamento (P7)")

# ===========================================================================
# PÁGINA 2 — Itens Likert
# ===========================================================================
elif page == PAGES[1]:
    st.title("Itens em escala Likert")
    st.caption(f"Construto **Utilidade percebida** (P8–P12) · escala ordinal de 5 pontos · n = {len(U)} respostas com bloco completo")
    if len(U) == 0:
        st.info("Nenhuma resposta no filtro atual.")
    else:
        st.plotly_chart(diverging_likert(U, ITENS_UTIL), width="stretch")
        st.caption("O neutro é dividido ao meio em torno do zero. Passe o mouse para ver contagens.")
        tab = []
        for code, label in ITENS_UTIL.items():
            s = U[code + "_n"].dropna()
            row = {"Item": label, "n": len(s), "Mediana": s.median(), "Moda": s.mode().iloc[0] if len(s) else np.nan}
            for v in range(1, 6):
                row[str(v)] = int((s == v).sum())
            agree = (s >= 4).mean()
            row["% concordam (4–5)"] = pct(agree)
            row["Margem de erro"] = moe_pp(margin_of_error(agree, len(s)))
            tab.append(row)
        st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")
        st.caption("Itens ordinais: reportamos mediana e moda; médias aparecem só no escore do construto (média dos 5 itens).")

# ===========================================================================
# PÁGINA 3 — Questões de pesquisa
# ===========================================================================
elif page == PAGES[2]:
    st.title("Respostas às questões de pesquisa")
    st.caption(
        f"n válidas no filtro = {len(V)} · n com bloco de utilidade = {len(U)} · "
        f"α = 0,05 · correção de Holm sobre a família de {sum(~np.isnan(list(R['raw_p'].values())))} testes"
    )

    # ---------------- QP1 ----------------
    st.header("QP1 · Quais indicadores de produtividade as equipes acompanham?")
    st.markdown("Proporção de respondentes que marcaram **Sim** para cada indicador nos últimos três meses "
                "(“Não sei” contado como não). Barras de erro: IC 95% de Wilson.")
    if len(V):
        st.plotly_chart(proportion_bars(R["props"]), width="stretch")
        cq = R["cochran"]
        top = R["props"].iloc[:7].sort_values("p", ascending=False)
        result_card(
            "As proporções de uso diferem entre os 7 indicadores listados?",
            "Cochran Q", f"Q = {fmt(cq['Q'])} (gl = {cq['k'] - 1})", cq["p"],
            R["holm"]["QP1 · Cochran Q"],
            f"η²Q = {fmt(cq['eta2'])}",
            f"{moe_pp(worst_moe(len(V)))} no pior caso (n = {len(V)}); por indicador na tabela abaixo",
            f"Indicadores ligados a **fluxo e prazo** dominam: {top.iloc[0]['indicador']} ({pct(top.iloc[0]['p'], 0)}), "
            f"{top.iloc[1]['indicador']} ({pct(top.iloc[1]['p'], 0)}) e {top.iloc[2]['indicador']} ({pct(top.iloc[2]['p'], 0)}). "
            f"Indicadores de **engenharia** aparecem bem menos: {top.iloc[-2]['indicador']} ({pct(top.iloc[-2]['p'], 0)}) e "
            f"{top.iloc[-1]['indicador']} ({pct(top.iloc[-1]['p'], 0)}). Diferenças menores que a margem de erro "
            f"({moe_pp(worst_moe(len(V)))}) não devem ser interpretadas como ranking.",
        )
        t = R["props"].copy()
        t["Proporção"] = t["p"].map(pct)
        t["Margem de erro"] = t["moe"].map(lambda x: moe_pp(x))
        t["IC 95% (Wilson)"] = [f"{pct(a, 0)} – {pct(b, 0)}" for a, b in zip(t["ci_lo"], t["ci_hi"])]
        st.dataframe(t[["indicador", "k", "n", "Proporção", "Margem de erro", "IC 95% (Wilson)"]]
                     .rename(columns={"indicador": "Indicador", "k": "Sim"}),
                     hide_index=True, width="stretch")
        st.caption(f"Média de indicadores acompanhados por respondente: {fmt(V['n_indicadores'].mean(), 1)} de 7 "
                   f"(mediana {fmt(V['n_indicadores'].median(), 0)}).")

    st.divider()
    # ---------------- QP2 ----------------
    st.header("QP2 · Como os profissionais percebem a utilidade desses indicadores?")
    if len(U):
        w = R["wilcoxon"]
        c = st.columns([2, 1])
        with c[0]:
            fig = go.Figure(go.Histogram(
                x=U["utilidade"], xbins=dict(start=0.9, end=5.1, size=0.2),
                marker=dict(color=BLUE, line=dict(color="white", width=2)),
                hovertemplate="Utilidade %{x}: %{y} respondentes<extra></extra>",
            ))
            fig.add_vline(x=3, line_dash="dot", line_color=INK2, annotation_text="neutro")
            fig.add_vline(x=U["utilidade"].median(), line_color=ORANGE, line_width=2,
                          annotation_text=f"mediana {fmt(U['utilidade'].median())}", annotation_position="top left")
            fig.update_xaxes(range=[0.9, 5.1], title_text="Escore de utilidade (média P8–P12)")
            fig.update_yaxes(title_text="Respondentes")
            st.plotly_chart(base_layout(fig, height=320, showlegend=False), width="stretch")
        with c[1]:
            st.metric("Mediana do escore", fmt(U["utilidade"].median()))
            st.metric("Percebem como úteis (escore ≥ 4)", pct(R["agree"], 0),
                      help="IC 95% Wilson: " + " – ".join(pct(x, 0) for x in R["agree_ci"]))
            st.metric("Margem de erro dessa proporção", moe_pp(R['agree_moe']))
        result_card(
            "A utilidade percebida é diferente do ponto neutro (3)?",
            "Wilcoxon 1 amostra", f"W = {fmt(w['stat'], 1)} (n = {w['n']})", w["p"],
            R["holm"]["QP2 · Wilcoxon (vs. 3)"],
            f"r rank-bisserial = {fmt(w['r'])} ({magnitude_r(w['r'])})",
            f"{moe_pp(R['agree_moe'])} sobre a proporção de quem acha útil (n = {len(U)})",
            f"A utilidade percebida está **acima do neutro**: {pct(R['agree'], 0)} dos respondentes têm escore ≥ 4. "
            f"Considerando a margem de erro, a proporção na população fica entre "
            f"{pct(R['agree_ci'][0], 0)} e {pct(R['agree_ci'][1], 0)} (IC 95%). "
            "O item com menor concordância é **P11 (decidir o que melhorar)** — ver página 2.",
        )

    st.divider()
    # ---------------- QP3 ----------------
    st.header("QP3 · A utilidade percebida varia com o tempo de experiência?")
    if len(U):
        a, b = st.columns(2)
        with a:
            st.plotly_chart(box_by_group(U, "P4", EXP_ORDER), width="stretch")
        with b:
            st.plotly_chart(box_by_group(U, "exp_bin", ["Menos de 3 anos", "3 anos ou mais"]),
                            width="stretch")
        kw, mw = R["kw"], R["mw"]
        result_card(
            "Quatro faixas de experiência (P4)",
            "Kruskal-Wallis", f"H = {fmt(kw['H'])} (gl = {kw['k'] - 1})", kw["p"],
            R["holm"]["QP3 · Kruskal-Wallis"],
            f"ε² = {fmt(kw['eps2'], 3)} ({magnitude_eps2(kw['eps2'])})",
            f"{moe_pp(worst_moe(len(U)))} (n = {len(U)}); grupos pequenos (menor n = "
            f"{min([(U['P4'] == g).sum() for g in EXP_ORDER if (U['P4'] == g).sum() > 0] or [0])})",
            "Faixas com poucos respondentes tornam este teste pouco poderoso; por isso agrupamos em duas faixas (abaixo).",
        )
        result_card(
            "Duas faixas: < 3 anos vs. ≥ 3 anos",
            "Mann-Whitney U", f"U = {fmt(mw['U'], 1)} (n = {mw['n1']} / {mw['n2']})", mw["p"],
            R["holm"]["QP3 · Mann-Whitney"],
            f"r rank-bisserial = {fmt(mw['r'])} ({magnitude_r(mw['r'])})",
            f"{moe_pp(worst_moe(len(U)))} (n = {len(U)})",
            "r > 0 indica utilidade maior no grupo de 3 anos ou mais. "
            + ("**Não há evidência** de diferença entre os grupos de experiência com esta amostra; "
               "ausência de significância não prova igualdade — o poder estatístico é baixo."
               if np.isnan(R["holm"]["QP3 · Mann-Whitney"]) or R["holm"]["QP3 · Mann-Whitney"] >= ALPHA
               else "Há diferença significativa entre os grupos após a correção de Holm."),
        )

    st.divider()
    # ---------------- QP4 ----------------
    st.header("QP4 · Acompanhar mais (e com mais frequência) se associa a perceber mais utilidade?")
    if len(U):
        a, b = st.columns(2)
        sf, sn = R["sp_freq"], R["sp_nind"]
        rng = np.random.default_rng(0)
        for col, xcol, title, xt, res in [
            (a, "freq_ord", "Frequência (P7) × utilidade", ["Nunca", "Raramente", "Mensal", "Semanal", "Diária"], sf),
            (b, "n_indicadores", "Nº de indicadores acompanhados × utilidade", None, sn),
        ]:
            d = U[[xcol, "utilidade"]].dropna()
            fig = go.Figure(go.Scatter(
                x=d[xcol] + rng.uniform(-0.12, 0.12, len(d)), y=d["utilidade"], mode="markers",
                marker=dict(size=10, color=BLUE, opacity=0.65, line=dict(color="white", width=2)),
                hovertemplate="x = %{x:.0f}<br>Utilidade = %{y:.2f}<extra></extra>",
            ))
            fig.update_yaxes(range=[0.8, 5.3], title_text="Utilidade percebida")
            if xt:
                fig.update_xaxes(tickvals=list(range(5)), ticktext=xt)
            else:
                fig.update_xaxes(title_text="Indicadores marcados como “Sim” (0–7)", dtick=1)
            base_layout(fig, height=330, showlegend=False,
                        title=dict(text=f"{title} · ρ = {fmt(res['rho'])}", font_size=14))
            col.plotly_chart(fig, width="stretch")
        result_card(
            "Frequência de acompanhamento × utilidade",
            "Spearman", f"ρ = {fmt(sf['rho'])} (n = {sf['n']})", sf["p"],
            R["holm"]["QP4 · Spearman (frequência)"],
            f"ρ = {fmt(sf['rho'])} ({magnitude_r(sf['rho'])})",
            f"{moe_pp(worst_moe(sf['n']))} (n = {sf['n']})",
            ("Associação **positiva** de magnitude média: times que acompanham com mais frequência tendem a ver mais utilidade, "
             "mas o efeito **não se mantém após a correção de Holm** — tratar como indício, não como conclusão. "
             if (sf["rho"] > 0 and R["holm"]["QP4 · Spearman (frequência)"] >= ALPHA) else
             "Associação significativa após a correção de Holm. " if R["holm"]["QP4 · Spearman (frequência)"] < ALPHA else "")
            + "“Não sei” em P7 é tratado como ausente. Correlação não implica causalidade.",
        )
        result_card(
            "Número de indicadores acompanhados × utilidade",
            "Spearman", f"ρ = {fmt(sn['rho'])} (n = {sn['n']})", sn["p"],
            R["holm"]["QP4 · Spearman (nº indicadores)"],
            f"ρ = {fmt(sn['rho'])} ({magnitude_r(sn['rho'])})",
            f"{moe_pp(worst_moe(sn['n']))} (n = {sn['n']})",
            ("**Associação positiva e significativa após Holm**: quem acompanha mais indicadores percebe mais utilidade. "
             if R["holm"]["QP4 · Spearman (nº indicadores)"] < ALPHA else
             "Sem evidência de associação após a correção de Holm. ")
            + "Conta os 7 indicadores nomeados em P6 (exclui “Outro”). Correlação não implica causalidade — "
              "times mais maduros podem tanto medir mais quanto valorizar mais as métricas.",
        )

    st.divider()
    st.subheader("Resumo da família de testes (correção de Holm)")
    st.dataframe(
        pd.DataFrame({
            "Teste": list(R["raw_p"].keys()),
            "p bruto": [fmt_p(v) for v in R["raw_p"].values()],
            "p ajustado (Holm)": [fmt_p(R["holm"][k]) for k in R["raw_p"]],
            "Decisão (α = 0,05)": ["Rejeita H0" if R["holm"][k] < ALPHA else "Não rejeita H0"
                                   if not np.isnan(R["holm"][k]) else "—" for k in R["raw_p"]],
        }),
        hide_index=True, width="stretch",
    )

# ===========================================================================
# PÁGINA 4 — Confiabilidade
# ===========================================================================
elif page == PAGES[3]:
    st.title("Confiabilidade do construto")
    st.markdown("**Utilidade percebida** é medida por 5 itens (P8–P12). A consistência interna é avaliada pelo **alfa de Cronbach**.")
    items = U[[i + "_n" for i in ITENS_UTIL]].rename(columns=lambda c: c.replace("_n", ""))
    if len(items.dropna()) < 3:
        st.info("Respostas insuficientes no filtro atual.")
    else:
        a = cronbach_alpha(items)
        lo, hi = alpha_bootstrap_ci(items)
        label = ("excelente" if a >= .9 else "bom" if a >= .8 else "aceitável" if a >= .7
                 else "questionável" if a >= .6 else "baixo")
        c = st.columns(3)
        c[0].metric("α de Cronbach", fmt(a, 3), label)
        c[1].metric("IC 95% (bootstrap, 2000 reamostras)", f"{fmt(lo, 2)} – {fmt(hi, 2)}")
        c[2].metric("n (listwise) · itens", f"{len(items.dropna())} · {items.shape[1]}")
        st.caption("Referência usual: α ≥ 0,70 aceitável; ≥ 0,80 bom; ≥ 0,90 excelente (pode indicar redundância).")

        rows = []
        total = items.sum(axis=1)
        for col in items.columns:
            rest = total - items[col]
            r_it = stats.spearmanr(items[col], rest).statistic
            rows.append({
                "Item": ITENS_UTIL[col],
                "Correlação item-resto (Spearman)": fmt(r_it, 3),
                "α se item excluído": fmt(cronbach_alpha(items.drop(columns=col)), 3),
            })
        st.subheader("Diagnóstico por item")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.subheader("Correlação entre itens (Spearman)")
        corr = items.corr(method="spearman")
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
            colorscale=[[0, "#c93a3b"], [0.5, "#efefef"], [1, "#1b64be"]],
            text=np.round(corr.values, 2), texttemplate="%{text}",
            hovertemplate="%{y} × %{x}: ρ = %{z:.2f}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(base_layout(fig, height=380), width="stretch")
        st.caption("A pergunta de atenção (P13) não faz parte do construto e não entra no cálculo.")

# ===========================================================================
# PÁGINA 5 — Respostas abertas
# ===========================================================================
elif page == PAGES[4]:
    st.title("Respostas abertas · codificação")
    st.markdown(
        "Codificação **aberta** (temas emergentes), com vários códigos por resposta. "
        "A tabela de códigos fica em `data/codificacao_abertas.csv`, separada dos dados brutos, "
        "ligada a cada resposta pelo carimbo de data/hora."
    )
    valid_ts = set(V["carimbo_raw"])
    cp = codes[(codes["questao"] == "P14") & codes["carimbo"].isin(valid_ts)].copy()
    n_resp_p14 = int(V["P14"].notna().sum())
    st.caption(f"P14 respondida por {n_resp_p14} de {len(V)} respondentes válidos (pergunta opcional).")
    if cp.empty:
        st.info("Sem respostas abertas codificadas no filtro atual.")
    else:
        exploded = cp.assign(codigo=cp["codigos"].str.split(";")).explode("codigo")
        freq = exploded["codigo"].value_counts()
        rows = [{"Código": k, "Tipo": CODEBOOK[k][0], "Tema": CODEBOOK[k][1],
                 "Respostas": int(freq.get(k, 0)),
                 "% de quem respondeu P14": pct(freq.get(k, 0) / len(cp), 0)} for k in CODEBOOK]
        t = pd.DataFrame(rows).sort_values(["Tipo", "Respostas"], ascending=[False, False])
        fig = go.Figure()
        for tipo, color in [("Utilidade", BLUE), ("Limitação", ORANGE)]:
            d = t[t["Tipo"] == tipo].sort_values("Respostas")
            fig.add_trace(go.Bar(
                y=d["Tema"], x=d["Respostas"], orientation="h", name=tipo,
                marker=dict(color=color, cornerradius=4),
                text=d["Respostas"], textposition="outside", textfont=dict(color=INK2),
                hovertemplate="%{y}: %{x} respostas<extra></extra>",
            ))
        fig.update_layout(barmode="group")
        st.plotly_chart(base_layout(fig, height=420, legend=dict(orientation="h", y=1.08)),
                        width="stretch")
        st.dataframe(t, hide_index=True, width="stretch")

        st.subheader("Respostas e códigos atribuídos")
        show = cp.merge(V[["carimbo_raw", "id", "P14"]], left_on="carimbo", right_on="carimbo_raw")
        st.dataframe(show[["id", "codigos", "P14"]].rename(
            columns={"id": "Resposta", "codigos": "Códigos", "P14": "Texto (P14)"}),
            hide_index=True, width="stretch")

    st.subheader("“Outro indicador” citado (P6a)")
    co = codes[(codes["questao"] == "P6a") & codes["carimbo"].isin(valid_ts)]
    if not co.empty:
        f = co["codigos"].map(CODEBOOK_OUTRO).value_counts().rename_axis("Categoria").reset_index(name="Respostas")
        st.dataframe(f, hide_index=True)
        st.caption("Uso de IA aparece como indicador novo, não previsto na lista fechada — candidato a item em uma próxima versão do questionário.")

# ===========================================================================
# PÁGINA 6 — Metodologia e desvios
# ===========================================================================
elif page == PAGES[5]:
    st.title("Metodologia e desvios em relação ao protocolo")
    n_val = len(valid_all)
    first, last = df_all["data_hora"].min(), df_all["data_hora"].max()
    st.info(
        "⚠️ **Revisar antes da apresentação:** os itens marcados com 🔧 precisam ser conferidos com "
        "o protocolo entregue na Parte 1 (datas, tamanho de amostra planejado e canais exatos)."
    )
    st.subheader("Desenho do estudo")
    st.markdown(f"""
- **Objetivo (GQM):** *Analisar* o uso de métricas de produtividade *com o propósito de* caracterizar
  *com respeito ao* uso e à utilidade percebida *do ponto de vista de* profissionais de software
  *no contexto de* equipes de desenvolvimento no Brasil.
- **População-alvo:** profissionais maiores de 18 anos atuando em equipes de software no Brasil, excluindo colegas da turma (filtro P2).
- **Amostragem:** não probabilística, por conveniência com bola de neve.
- **Instrumento:** Google Forms, 14 itens · P6 nominal (Sim/Não/Não sei) · P7 ordinal · P8–P12 Likert 1–5 (construto *Utilidade*) · P13 atenção · P14 aberta.
- **Coleta:** {first:%d/%m/%Y} a {last:%d/%m/%Y} · {len(df_all)} respostas recebidas, {n_val} válidas.
- **Análise:** descritiva; Cochran Q (QP1), Wilcoxon 1 amostra vs. 3 (QP2), Kruskal-Wallis e Mann-Whitney (QP3),
  Spearman (QP4); efeitos: η²Q, r rank-bisserial, ε², ρ; correção de Holm; margem de erro e IC de Wilson a 95%.
""")
    st.subheader("Desvios e justificativas")
    desvios = pd.DataFrame([
        {"Planejado": "Mínimo de 50 respostas válidas (🔧 conferir n do protocolo)",
         "Executado": f"{n_val} respostas válidas",
         "Justificativa / impacto": f"Prazo de coleta curto ({(last - first).days + 1} dias). Margem de erro no pior caso sobe de ±13,9 para "
                                    f"±{fmt(worst_moe(n_val) * 100, 1)} p.p.; conclusões reportadas dentro desse limite e testes têm poder reduzido."},
        {"Planejado": "Escore de utilidade sobre todas as respostas válidas",
         "Executado": f"{int(valid_all['bloco_util_completo'].sum())} respostas no bloco P8–P12",
         "Justificativa / impacto": "Quem respondeu “Nunca”/“Não sei” em P7 pulou o bloco por ramificação. Mantidos na QP1."},
        {"Planejado": "Kruskal-Wallis com 4 faixas de experiência",
         "Executado": "Mantido + Mann-Whitney com 2 faixas (< 3 anos vs. ≥ 3 anos)",
         "Justificativa / impacto": "Faixa “Menos de 1 ano” e “3 a 5 anos” com n muito pequeno. Análise adicional declarada, incluída na correção de Holm."},
        {"Planejado": "Segmentação por porte da organização",
         "Executado": "Apenas como filtro descritivo",
         "Justificativa / impacto": "≈ 82% dos respondentes em organizações com 250+ pessoas; grupos pequenos demais para teste."},
        {"Planejado": "Lista fechada de indicadores em P6",
         "Executado": "Codificação adicional de P6a",
         "Justificativa / impacto": "5 respostas citaram uso de IA como indicador — tema emergente, não previsto."},
    ])
    st.dataframe(desvios, hide_index=True, width="stretch")

    st.subheader("Ameaças à validade e limitações")
    st.markdown(f"""
- **Não resposta / autosseleção:** quem se interessa por métricas tende a responder mais → possível viés para utilidade alta.
- **Desejabilidade social:** respondentes podem avaliar positivamente práticas do próprio time. Mitigação: anonimato, sem e-mail coletado.
- **Cobertura:** amostra concentrada em organizações grandes (250+) e em desenvolvimento; não generalizar para startups.
- **Conveniência + bola de neve:** a margem de erro ({moe_pp(worst_moe(n_val))}) é uma referência; ela supõe amostra aleatória, que não é o caso.
- **Construto:** α ≈ 0,80 com IC largo (0,60–0,90) por causa do n; P11 tem a menor correlação item-resto (ver página 4).
- **Efeito teto:** poucos valores abaixo de 3 reduzem a variância e o poder para detectar diferenças entre grupos.
""")
    st.subheader("Ética e LGPD")
    st.markdown("TCLE na abertura (P1); nenhum dado identificável coletado (sem nome nem e-mail); "
                "respostas abertas revisadas para não expor pessoas ou empresas; dados armazenados no repositório do grupo apenas com carimbo de data/hora.")

# ===========================================================================
# PÁGINA 7 — Evidências da coleta
# ===========================================================================
elif page == PAGES[6]:
    st.title("Evidências da coleta")
    st.markdown("Exportação bruta do Google Forms com **data e hora de cada resposta** — sem dados pessoais.")
    d = df_all.copy()
    d["dia"] = d["data_hora"].dt.date
    daily = d.groupby(["dia", "valida"]).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily.index, y=daily[True], name="Válidas",
                         marker=dict(color=BLUE, line=dict(color="white", width=2)),
                         hovertemplate="%{x}: %{y} válidas<extra></extra>"))
    fig.add_trace(go.Bar(x=daily.index, y=daily[False], name="Descartadas",
                         marker=dict(color=ORANGE, line=dict(color="white", width=2)),
                         hovertemplate="%{x}: %{y} descartadas<extra></extra>"))
    cum = daily.sum(axis=1).cumsum()
    fig.update_layout(barmode="stack")
    base_layout(fig, height=330, legend=dict(orientation="h", y=1.1),
                title=dict(text="Respostas por dia", font_size=14))
    fig.update_xaxes(tickformat="%d/%m")
    st.plotly_chart(fig, width="stretch")

    fig2 = go.Figure(go.Scatter(x=cum.index, y=cum.values, mode="lines+markers",
                                line=dict(color=BLUE, width=2), marker=dict(size=8),
                                hovertemplate="%{x}: %{y} acumuladas<extra></extra>"))
    fig2.add_hline(y=50, line_dash="dot", line_color=INK2, annotation_text="meta: 50 válidas")
    base_layout(fig2, height=280, title=dict(text="Respostas acumuladas", font_size=14))
    fig2.update_xaxes(tickformat="%d/%m")
    st.plotly_chart(fig2, width="stretch")

    st.subheader("Registro bruto (carimbo de data/hora e status)")
    st.dataframe(d[["id", "carimbo_raw", "P3", "P4", "valida", "motivo_descarte"]]
                 .rename(columns={"id": "Resposta", "carimbo_raw": "Carimbo do Forms", "P3": "Função",
                                  "P4": "Experiência", "valida": "Válida", "motivo_descarte": "Motivo do descarte"}),
                 hide_index=True, width="stretch")
    st.download_button("Baixar exportação bruta (CSV)", raw_bytes, "respostas_brutas.csv", "text/csv")
    st.caption("Na apresentação: abrir também o painel do Google Forms ao vivo e as capturas datadas dos canais de divulgação.")
