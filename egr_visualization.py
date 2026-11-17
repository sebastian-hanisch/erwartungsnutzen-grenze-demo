"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import egr_allais as X
import egr_constants as C
import egr_noise as N
import egr_rdu as R


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

def build_eu_rho(x, a, b, c, rho_a):
    """Beide EU-Differenzen (B − A und C − D) bei Exponentialnutzen über ρ (logarithmische Achse); genau gespiegelt, ein Nulldurchgang bei ρ_A."""
    rhos = np.logspace(1, 5, 300)
    d1, d2 = X.eu_ueber_rho(x, a, b, c, rhos)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rhos, y=d1, mode="lines", line=dict(color=C.COLOR_B, width=3), name="Frage 1: EU(B) − EU(A)", hovertemplate="ρ = %{x:.0f}: %{y:.5f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=rhos, y=d2, mode="lines", line=dict(color=C.COLOR_A, width=3, dash="dash"), name="Frage 2: EU(C) − EU(D)", hovertemplate="ρ = %{x:.0f}: %{y:.5f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.8)", width=1))
    if rho_a is not None and 10 <= rho_a <= 1e5:
        fig.add_vline(x=rho_a, line=dict(color=C.COLOR_LINE, width=2, dash="dot"))
        fig.add_annotation(x=np.log10(rho_a), y=1, yref="paper", text=f"ρ_A = {rho_a:.0f}", showarrow=False, bgcolor="rgba(255,255,255,0.85)", font=dict(color="#222"))
    fig.update_xaxes(title_text="ρ (GE), logarithmisch", type="log")
    fig.update_yaxes(title_text="Nutzendifferenz bei u(x0) = 0, u(x2) = 1")
    return _base(fig)


def build_muster_balken(normiert, unnormiert, nvec):
    namen = [f"({m[0]}, {m[1]})" for m in X.MUSTER]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[100.0 * normiert[m] / nvec for m in X.MUSTER], name="normiert (u0 = 0, u2 = 1, t gleichverteilt)", marker_color=C.COLOR_LINE,
                         hovertemplate="%{x}: %{y:.3f} %<extra></extra>"))
    fig.add_trace(go.Bar(x=namen, y=[100.0 * unnormiert[m] / nvec for m in X.MUSTER], name="unnormiert (u0, u1, u2 gleichverteilt in [0, 1])", marker_color=C.MUSTER_FARBEN[3],
                         hovertemplate="%{x}: %{y:.3f} %<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Anteil der Vektoren (%)", range=[0, 105])
    return _base(fig)


# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

def build_fenster(r):
    """Zwei Streifen auf der t-Achse: wo Frage 1 B wählt (t > t*), wo Frage 2 C wählt (t < a/q); das Überlappungsfenster ist (B, C)."""
    lo = float(r["lo"])
    ob2 = min(1.0, float(r["a"] / r["q"])) if r["q"] > 0 else 1.0
    fig = go.Figure()
    fig.add_shape(type="rect", x0=lo, x1=1.0, y0=0.55, y1=0.95, fillcolor=C.COLOR_B, opacity=0.55, line=dict(width=0))
    fig.add_shape(type="rect", x0=0.0, x1=ob2, y0=0.05, y1=0.45, fillcolor=C.COLOR_A, opacity=0.55, line=dict(width=0))
    if float(r["laenge"]) > 0:
        fig.add_shape(type="rect", x0=lo, x1=ob2, y0=0.0, y1=1.0, fillcolor="rgba(224,160,48,0.35)", line=dict(color="#E0A030", width=2))
    fig.add_vline(x=float(r["t"]), line=dict(color="#222", width=2, dash="dot"))
    fig.add_annotation(x=(lo + 1.0) / 2 if lo < 1 else 0.99, y=0.75, text="Frage 1: B", showarrow=False, font=dict(color="#fff"))
    fig.add_annotation(x=min(ob2, 1.0) - (min(ob2, 1.0) - 0.94) / 2, y=0.25, text="Frage 2: C", showarrow=False, font=dict(color="#fff"))
    fig.update_xaxes(title_text="Nutzenwert t = u(x1) bei u(x0) = 0, u(x2) = 1", range=[0.94, 1.0])
    fig.update_yaxes(visible=False, range=[0, 1])
    return _base(fig, height=210)


def build_fenster_ueber_q(a_pct, b_pct, q_aktuell):
    from egr_evaluation import fenster_ueber_q

    qs = np.round(np.arange(28.0, 40.0001, 0.5), 1)
    laengen = [100.0 * v for v in fenster_ueber_q(a_pct, b_pct, qs.tolist())]
    fig = go.Figure(go.Scatter(x=qs, y=laengen, mode="lines+markers", line=dict(color=C.COLOR_LINE, width=3), hovertemplate="q = %{x} %: Fenster %{y:.2f} %<extra></extra>", name="Fenster (B, C)"))
    fig.add_vline(x=q_aktuell, line=dict(color="#222", width=2, dash="dot"))
    fig.update_xaxes(title_text="q: Wahrscheinlichkeit von x1 in D (%)")
    fig.update_yaxes(title_text="Anteil der Nutzenwerte (%)")
    return _base(fig, height=260)


# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

def build_randsumme(r):
    fig = go.Figure(go.Histogram(x=r["summen"], xbins=dict(start=0.0, end=2.0, size=0.02), marker_color=C.COLOR_LINE, name="Summe je Wiederholung", hovertemplate="%{x}: %{y} Wiederholungen<extra></extra>"))
    for xv, text, farbe in ((1.0, "1", "#555"), (1.5, "3/2", C.COLOR_A), (float(N.KT_SUMME), "119/72 (Beispielwert)", "#E0A030")):
        fig.add_vline(x=xv, line=dict(color=farbe, width=2, dash="dash"))
        fig.add_annotation(x=xv, y=1, yref="paper", text=text, showarrow=False, bgcolor="rgba(255,255,255,0.85)", font=dict(color="#222"), yanchor="bottom")
    fig.update_xaxes(title_text="Anteil B plus Anteil C in einer Wiederholung", range=[0.4, 1.9])
    fig.update_yaxes(title_text="Wiederholungen")
    return _base(fig)


def build_rand_balken(r):
    namen = ["P(B)", "P(C)", "P(B und C)"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen[:2], y=[100 * r["p_b"], 100 * r["p_c"]], name="Population (Rechnung)", marker_color=C.COLOR_B, hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Bar(x=namen, y=[100 * r["sim_b"], 100 * r["sim_c"], 100 * r["sim_bc"]], name="Simulation (Mittel über 1000 Wiederholungen)", marker_color=C.COLOR_LINE, hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    if r["gleich"]:
        fig.add_hline(y=100 * r["orthant"], line=dict(color=C.COLOR_A, dash="dash", width=2))
        fig.add_annotation(x=2, y=100 * r["orthant"], text="Orthantformel", showarrow=False, yshift=12, font=dict(color=C.COLOR_A))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Anteil (%)", range=[0, 105])
    return _base(fig)


# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

def _diskrete_skala(farben):
    n = len(farben)
    skala = []
    for i, f in enumerate(farben):
        skala += [[i / n, f], [(i + 1) / n, f]]
    return skala


def _legende_spuren(fig, namen, farben):
    for n, f in zip(namen, farben):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=f, size=12, symbol="square"), name=n, showlegend=True))


def build_rdu_heatmap(code, gamma, alpha):
    namen = [f"({m[0]}, {m[1]})" for m in X.MUSTER]
    fig = go.Figure(go.Heatmap(z=code, x=R.GAMMA_GITTER, y=R.ALPHA_GITTER, zmin=-0.5, zmax=3.5, colorscale=_diskrete_skala(C.MUSTER_FARBEN), showscale=False,
                               hovertemplate="γ = %{x}, α = %{y}: Code %{z}<extra></extra>"))
    _legende_spuren(fig, namen, C.MUSTER_FARBEN)
    fig.add_trace(go.Scatter(x=[gamma], y=[alpha], mode="markers", marker=dict(color="#fff", size=12, line=dict(color="#111", width=2)), name="gewählter Punkt", hovertemplate="γ = %{x}, α = %{y}<extra></extra>"))
    fig.update_xaxes(title_text="γ (Krümmung der Gewichtung)")
    fig.update_yaxes(title_text="α (Krümmung des Werts)")
    return _base(fig, height=380)


# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

def build_intervall_gitter(z, farben, namen, l_k, u_k, achsen_text):
    """Heatmap über (l, u) mit l <= u (Rasterpunkte k); Code z je Punkt, darunter die Diagonale leer."""
    ks = np.arange(z.shape[0])
    fig = go.Figure(go.Heatmap(z=z, x=ks, y=ks, zmin=-0.5, zmax=len(farben) - 0.5, colorscale=_diskrete_skala(farben), showscale=False, hoverongaps=False,
                               hovertemplate="l = %{x}, u = %{y}: Code %{z}<extra></extra>"))
    _legende_spuren(fig, namen, farben)
    fig.add_trace(go.Scatter(x=[min(l_k, u_k)], y=[max(l_k, u_k)], mode="markers", marker=dict(color="#fff", size=12, line=dict(color="#111", width=2)), name="gewähltes Intervall"))
    fig.update_xaxes(title_text="untere Grenze l (Rasterpunkt k)")
    fig.update_yaxes(title_text=achsen_text)
    return _base(fig, height=380)
