"""Streamlit front end. Reads only frozen predictions, features and explanations."""

import base64
import json
from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.common import CFG, DATA, MODEL, REPORT, ROOT

st.set_page_config(
    page_title="F1 Race Prediction Engine", page_icon="🏁", layout="wide"
)
st.html("<style>" + (ROOT / "style.css").read_text() + "</style>")
HOT = "#ff5558"
ICE = "#83c6fc"
COLORS = {
    "mercedes": "#47daca",
    "mclaren": "#ff9433",
    "ferrari": "#f6474c",
    "red_bull": "#6485fa",
    "aston_martin": "#38bb92",
    "haas": "#ced3df",
    "alpine": "#ed8ac3",
    "williams": "#67b5ff",
    "rb": "#9baaff",
    "audi": "#ee6569",
    "cadillac": "#d2c8af",
}


def team(k: str) -> str:
    return {"rb": "RB", "red_bull": "Red Bull", "mclaren": "McLaren"}.get(
        k, k.replace("_", " ").title()
    )


def pct(v: float) -> str:
    if v < 0.001:
        return "&lt;0.1%"
    if v > 0.999:
        return "&gt;99.9%"
    return f"{v:.1%}"


def section(label: str, detail: str = "") -> None:
    st.html(
        f'<div class="barline"><div class="section">{escape(label)}</div><div class="smalltext">{escape(detail)}</div></div>'
    )


def chart(fig: go.Figure, height: int = 365) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 38, "r": 18, "t": 15, "b": 42},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dfe4ee",
        legend={"orientation": "h", "y": -0.23, "title_text": ""},
    )
    fig.update_xaxes(gridcolor="#272c38", automargin=True)
    fig.update_yaxes(gridcolor="#272c38", automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


@st.cache_data
def load(path: str, modified: int) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def read(path) -> pd.DataFrame:
    return load(str(path), path.stat().st_mtime_ns)


def titlebar() -> str:
    st.html(
        '<div class="mast"><div class="brand"><i></i><b>F1</b> Race Prediction Engine</div><div class="rail">Race analytics &nbsp; / &nbsp; 2018 – 2026</div></div>'
    )
    return st.segmented_control(
        "Workspace",
        ["Race forecast", "Driver comparison", "Model performance", "Explainability"],
        default="Race forecast",
        required=True,
        label_visibility="collapsed",
        width="stretch",
    )


def banner(row: pd.Series) -> None:
    shapes = DATA / "outlines.json"
    route = json.loads(shapes.read_text()).get(row.circuit) if shapes.exists() else None
    art = ""
    if route and route["from"] <= row.event:
        trace = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 310 138"><polyline points="{escape(route["points"])}" stroke="#ff5155" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round" fill="none"/></svg>"""
        src = base64.b64encode(trace.encode()).decode()
        art = f"""<img class="route" alt="Qualifying lap · {route["from"]}" src="data:image/svg+xml;base64,{src}">"""
    mode = {
        "test": "Held-out replay",
        "tuning": "Tuning replay",
        "validation": "Validation replay",
        "live": "Pre-race forecast",
    }[row.split]
    st.html(f"""<div class="banner"><div><div class="flag">{mode} &nbsp; / &nbsp; Round {row.event[-2:]}</div>
    <h1>{escape(row.gp)}</h1><div class="smalltext">Data cutoff &nbsp; {row.cutoff:%d %b %Y · %H:%M} UTC &nbsp; &nbsp; | &nbsp; &nbsp; Generated &nbsp; {row.generated_at:%d %b %Y · %H:%M} UTC</div></div>{art}</div>""")


def selectors(pred: pd.DataFrame, chosen: str):
    left, mid, right = st.columns([1, 2.5, 1.7])
    year = left.selectbox("Season", sorted(pred.season.unique(), reverse=True))
    options = (
        pred[pred.season == year]
        .drop_duplicates("event")
        .sort_values("event", ascending=False)
        .set_index("event")
        .gp
    )
    event = mid.selectbox("Grand Prix", options.index, format_func=lambda e: options[e])
    names = pred[pred.event == event].model.unique().tolist()
    names.sort(key=lambda m: (m != chosen, m))
    model = right.selectbox(
        "Forecast model",
        names,
        format_func=lambda m: m + (" · selected" if m == chosen else ""),
    )
    return pred[(pred.event == event) & (pred.model == model)].sort_values("predicted")


def race_page(p: pd.DataFrame, selected: str) -> None:
    field = selectors(p, selected)
    best = field.iloc[0]
    banner(best)
    for col, (_, row) in zip(st.columns(3), field.head(3).iterrows(), strict=False):
        color = COLORS.get(row.team, ICE)
        col.html(f"""<div class="candidate" style="--team:{color}"><div><div class="eyebrow">P0{int(row.predicted)} · {escape(team(row.team))}</div>
        <span>{escape(row["name"])}</span></div><div style="text-align:right"><strong>{pct(row.p_win)}</strong><div class="eyebrow">Win</div></div></div>""")
    section("Predicted order", f"{len(field)} qualifiers   /   {best.model}")
    rows = []
    for r in field.itertuples():
        bars = "".join(
            f'<td><span class="gauge"><i style="width:{v * 100:.3f}%;background:{color}"></i></span>{pct(v)}</td>'
            for v, color in [
                (r.p_win, HOT),
                (r.p_podium, "#a7b7d7"),
                (r.p_top10, "#8c9aad"),
            ]
        )
        rows.append(
            f'<tr><td>{r.predicted:02}</td><td><b style="--team:{COLORS.get(r.team, ICE)}">{escape(r.name)}</b></td><td>{r.qualifying}</td><td>{r.expected:.2f}</td>{bars}</tr>'
        )
    st.html(
        '<div class="scrollbox"><table aria-label="Pre-race probabilities"><thead><tr>'
        + "".join(
            "<th>" + s + "</th>"
            for s in ["Pos", "Driver", "Qual.", "Expected", "Win", "Podium", "Top 10"]
        )
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )
    st.caption(
        "Expected position averages possible outcomes. The order sorts model scores. Probabilities are rounded, and top-10 estimates can be overconfident. Replays use archived data and were generated after the event."
    )
    st.download_button(
        "Export this forecast",
        field.drop(columns=["finish", "dnf"], errors="ignore").to_csv(index=False),
        f"{best.event}-{best.model}.csv",
        "text/csv",
    )


def drivers_page(p: pd.DataFrame, x: pd.DataFrame) -> None:
    st.header("Driver comparison")
    options = (
        p.drop_duplicates("event")
        .sort_values("event", ascending=False)
        .set_index("event")
        .gp
    )
    event = st.selectbox(
        "Compare before",
        options.index,
        format_func=lambda e: e[:4] + " · " + options[e],
    )
    field = x[x.event == event].sort_values("qualifying")
    if field.empty:
        st.info("Refresh processed entries for this event.")
        return
    row = field.iloc[0]
    hist = x[(x.race_time < row.cutoff) & x.finish.notna()].copy()
    a, b = st.columns(2)
    picks = []
    for i, col in enumerate([a, b]):
        name = col.selectbox("Driver " + str(i + 1), field.name.tolist(), index=i)
        driver = field[field.name == name].iloc[0]
        g = hist[hist.driver == driver.driver]
        mate = field[(field.team == driver.team) & (field.driver != driver.driver)]
        track = g[g.circuit == row.circuit]
        col.metric(
            "Last five · mean finish",
            f"{g.tail(5).finish.mean():.2f}" if len(g) else "Debut",
        )
        col.write(f"**{team(driver.team)}** · qualified P{driver.qualifying}")
        if len(mate):
            col.caption(
                f"Teammate {mate.name.iloc[0]} qualified P{mate.qualifying.iloc[0]}"
            )
        col.caption(
            f"{len(g)} prior results · "
            + (
                f"{len(track)} at this track, mean P{track.finish.mean():.1f}"
                if len(track)
                else "First appearance here"
            )
        )
        picks.append(name)
    recent = hist[hist.name.isin(picks)].copy()
    section("Historical results", "Only events before the selected race")
    mode = st.radio("Measure", ["Finish", "Qualifying"], horizontal=True)
    sub = recent[recent.event.isin(sorted(recent.event.unique())[-16:])]
    fig = px.line(
        sub,
        x="event",
        y=mode.lower(),
        color="name",
        hover_data=["gp", "team"],
        markers=True,
        color_discrete_sequence=[HOT, ICE],
        labels={"event": "Season and round", mode.lower(): "Position"},
    )
    fig.update_yaxes(autorange="reversed")
    chart(fig)
    st.dataframe(
        recent[
            ["event", "gp", "name", "team", "qualifying", "finish", "status"]
        ].sort_values("event", ascending=False),
        hide_index=True,
        width="stretch",
    )


def performance_page(p: pd.DataFrame, selected: str) -> None:
    st.header("Model performance")
    tab = read(REPORT / "benchmark.csv")
    left, right = st.columns(2)
    split = left.selectbox(
        "Evaluation period",
        ["test", "validation", "tuning"],
        format_func=lambda k: {
            "test": "2026 · held-out test",
            "validation": "2024–25 · model selection",
            "tuning": "2022–23 · tuning",
        }[k],
    )
    m = right.selectbox(
        "Inspect model", sorted(tab.model.unique(), key=lambda v: (v != selected, v))
    )
    table = tab[tab.split == split]
    result = table[table.model == m].iloc[0]
    for col, label, v in zip(
        st.columns(4),
        ["Order MAE", "Winner hit rate", "Podium F1", "Winner log loss"],
        [
            f"{result.mae:.2f}",
            f"{result.win_accuracy:.1%}",
            f"{result.podium_f1:.3f}",
            f"{result.win_logloss:.3f}",
        ],
        strict=False,
    ):
        col.metric(label, v)
    section("Benchmark", f"{int(result.races)} races · lower selection score is better")
    cols = [
        "model",
        "objective",
        "mae",
        "rmse",
        "spearman",
        "kendall",
        "win_accuracy",
        "win_logloss",
        "podium_f1",
        "podium_brier",
        "top10_f1",
    ]
    st.dataframe(
        table[cols].round(3), hide_index=True, width="stretch", height="content"
    )
    st.caption(
        "Selection score = MAE + 0.5 × winner log loss + 5 × podium Brier. Model choice was frozen before the test season."
    )
    sample = p[(p.split == split) & (p.model == m)]
    left, right = st.columns(2)
    with left:
        section("Actual vs predicted")
        fig = px.scatter(
            sample,
            x="predicted",
            y="finish",
            color="dnf",
            hover_data=["name", "gp", "season"],
            opacity=0.6,
            color_continuous_scale=[ICE, HOT],
            labels={"predicted": "Predicted position", "finish": "Actual position"},
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.add_shape(
            type="line", x0=1, x1=22, y0=1, y1=22, line={"color": "#aaa", "dash": "dot"}
        )
        chart(fig, 315)
        st.caption("Red indicates a non-finish. Blue indicates a finish.")
    with right:
        section("Probability calibration")
        target = st.selectbox(
            "Outcome", ["win", "podium", "top10"], label_visibility="collapsed"
        )
        from src.diagnostics import calibration

        table = calibration(sample)
        fig = px.line(
            table[table.target == target],
            x="forecast",
            y="observed",
            markers=True,
            hover_data=["n"],
            color_discrete_sequence=[HOT],
        )
        fig.add_shape(
            type="line", x0=0, x1=1, y0=0, y1=1, line={"color": "#aaa", "dash": "dot"}
        )
        chart(fig, 263)
        st.caption("The diagonal represents perfect calibration. Hover for bin sizes.")
    section("Race history", "Mean absolute error by round")
    history = read(REPORT / "backtest.csv")
    chart(
        px.line(
            history[(history.model == m) & (history.split == split)],
            x="event",
            y="mae",
            hover_data=["gp"],
            markers=True,
            color_discrete_sequence=[HOT],
        ),
        290,
    )


def explain_page(p: pd.DataFrame) -> None:
    st.header("Explainability")
    a = read(DATA / "attributions.parquet")
    col1, col2, col3 = st.columns(3)
    m = col1.selectbox(
        "Score model",
        sorted(a.model.unique(), key=lambda n: (n != "Gradient Boosting", n)),
    )
    events = (
        p[p.split == "test"]
        .drop_duplicates("event")
        .sort_values("event", ascending=False)
        .set_index("event")
        .gp
    )
    event = col2.selectbox(
        "Held-out race", events.index, format_func=lambda e: events[e]
    )
    field = p[(p.event == event) & (p.model == m)].sort_values("predicted")
    name = col3.selectbox("Driver", field.name.tolist())
    subset = a[a.model == m]
    one = subset[(subset.event == event) & (subset.name == name)]
    row = field[field.name == name].iloc[0]
    st.write(
        f"**{name} · predicted P{row.predicted}** &nbsp; / &nbsp; {m} score {row.score:+.2f} &nbsp; / &nbsp; reference {one.base.iloc[0]:+.2f}"
    )
    st.caption(
        "Positive values improve the ranking score. Contributions describe model associations, not causes or changes in percentage points. Tree models use TreeSHAP. Linear models and single-input baselines use exact additive contributions."
    )
    global_imp = (
        subset.assign(impact=subset.contribution.abs())
        .groupby("feature")
        .impact.mean()
        .nlargest(12)
        .sort_values()
    )
    local = one.set_index("feature").contribution
    local = local.loc[local.abs().nlargest(12).index].sort_values()
    for col, values, label in zip(
        st.columns(2),
        [local, global_imp],
        ["Driver contributions", "Mean absolute contribution"],
        strict=False,
    ):
        with col:
            section(label)
            fig = go.Figure(
                go.Bar(
                    x=values,
                    y=values.index,
                    orientation="h",
                    marker_color=[ICE if x >= 0 else HOT for x in values],
                    hovertemplate="%{y}   %{x:+.3f}<extra></extra>",
                )
            )
            chart(fig, 410)
    section("Across the field", "Held-out driver scores")
    feature = st.selectbox("Feature", global_imp.index[::-1])
    plot = subset[subset.feature == feature].merge(
        p[(p.model == m) & (p.split == "test")][
            ["event", "driver", "qualifying", "gp"]
        ],
        on=["event", "driver"],
    )
    chart(
        px.scatter(
            plot,
            x="qualifying",
            y="contribution",
            hover_data=["name", "gp"],
            color_discrete_sequence=[ICE],
            opacity=0.6,
        ),
        290,
    )


def main() -> None:
    page = titlebar()
    if not (DATA / "predictions.parquet").exists():
        st.info(
            "Build the data and run python -m src.backtest first. See the README for the pipeline."
        )
        return
    selected = json.loads((MODEL / "selection.json").read_text())["selected"]
    p = read(DATA / "predictions.parquet")
    live = DATA / "live.parquet"
    if live.exists():
        current = read(live)
        if current.race_time.min() > pd.Timestamp.now(tz="UTC"):
            p = pd.concat([p, current])
    if page == "Race forecast":
        race_page(p, selected)
    elif page == "Driver comparison":
        drivers_page(p, read(DATA / "features.parquet"))
    elif page == "Model performance":
        performance_page(p, selected)
    else:
        explain_page(p)
    st.divider()
    st.caption(
        f"Independent research project · FastF1 / Jolpica and OpenF1 · {CFG['holdout']} test · Forecasts conditional on qualifying coverage · No affiliation with Formula 1."
    )


if __name__ == "__main__":
    main()
