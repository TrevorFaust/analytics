"""Have the green states switched off coal, oil, and natural gas?

Four measurements for each state, from the Energy Information Administration's
2024 state energy accounts. A principal component fit collapses them into two
combinations: how heavy the economy is, and how renewable the fuel is.
The page walks the pictures. The fit is the picture, not the title.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas
import plotly.graph_objects as go

import published

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "energy"
BTU_PATH = DATA / "use_all_btu.csv"
INDICATOR_PATH = DATA / "energy_indicators.csv"
CO2_PATH = DATA / "co2_all.csv"
ENERGY_PUBLISHED = DATA / "published" / "energy.pkl"
ENERGY_VERSION = 1

EARLIER = 2005
LATEST = 2024

FUELS = ("CLTCB", "NGTCB", "PATCB", "NUETB", "RETCB")
FEATURES = ("re", "coal", "person", "dollar")
FEATURE_LABELS = {
    "re": "Renewable share",
    "coal": "Coal share",
    "person": "Energy per person",
    "dollar": "Energy per dollar",
}

TITLE = "Have the green states switched?"
LINE_CAST = ("IA", "SD", "KS", "OK", "TX", "CA", "WA")
BOARD = ("ME", "WA", "ID", "OR", "SD", "IA", "KS", "CA", "NY", "TX", "ND", "WY")
PACE_FROM = 2015
AHEAD = 2033
FORECAST_CAST = ("ME", "WA", "ID", "OR", "SD", "IA", "KS", "CA")
PATH_CAST = ("SD", "IA", "KS", "OK", "WA", "OR", "ME", "CA", "NY", "TX", "WY", "ND", "AK")
LINE_COLORS = {
    "IA": "#e6b325",
    "SD": "#f3efe4",
    "KS": "#e07a28",
    "OK": "#e04b45",
    "TX": "#a06ad4",
    "CA": "#2aafc4",
    "WA": "#3cba6a",
    "OR": "#8fd0c4",
    "ME": "#d98b4a",
    "NY": "#7eb6e0",
    "WY": "#e6b325",
    "ND": "#e04b45",
    "AK": "#f3efe4",
}

INK = "#f3efe4"
MUTED = "#d9d3c5"
GRID = "#3a4150"
GOLD = "#e6b325"
TEAL = "#2aafc4"
CORAL = "#e07a28"
PLOT = "#1c1f26"
PANEL = "#21242b"
RULE = "#4c5566"

NAMES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}


@dataclass(frozen=True)
class Study:
    states: pandas.DataFrame
    earlier: pandas.DataFrame
    yearly: pandas.DataFrame
    loadings: pandas.DataFrame
    weight_var: float
    renewable_var: float


def _series(frame: pandas.DataFrame, code: str) -> pandas.DataFrame:
    rows = frame.loc[frame["MSN"].eq(code)].set_index("State")
    years = [column for column in rows.columns if str(column).isdigit()]
    values = rows.loc[:, years].apply(pandas.to_numeric, errors="coerce")
    values.columns = [str(column) for column in values.columns]
    return values


def _year_frame(tables: dict[str, pandas.DataFrame], year: int) -> pandas.DataFrame:
    column = str(year)
    frame = pandas.DataFrame({name: table[column] for name, table in tables.items()})
    frame = frame.drop(index=["US", "DC"], errors="ignore")
    frame = frame.loc[frame.index.isin(NAMES)]
    frame["stack"] = frame.loc[:, list(FUELS)].sum(axis=1)
    frame = frame.loc[frame["stack"].gt(0) & frame["pop"].gt(0) & frame["TETCB"].gt(0)]
    frame["re"] = frame["RETCB"] / frame["stack"]
    frame["coal"] = frame["CLTCB"] / frame["stack"]
    frame["gas"] = frame["NGTCB"] / frame["stack"]
    frame["oil"] = frame["PATCB"] / frame["stack"]
    frame["nuclear"] = frame["NUETB"] / frame["stack"]
    frame["hydro"] = frame["HYTCB"] / frame["stack"]
    frame["ws"] = (frame["WYTCB"] + frame["SOTCB"]) / frame["stack"]
    frame["bio"] = frame["BMTCB"] / frame["stack"]
    frame["geo"] = (frame["re"] - frame["hydro"] - frame["ws"] - frame["bio"]).clip(lower=0)
    frame["biofuel"] = frame["BFTCB"] / frame["stack"]
    frame["wood"] = frame["WDTCB"] / frame["stack"]
    frame["person"] = frame["TETCB"] / frame["pop"]
    frame["dollar"] = frame["TETPV"] / 1000
    frame["export"] = (-frame["ELISB"].clip(upper=0)) / 1000
    frame["code"] = frame.index
    frame["name"] = frame["code"].map(NAMES)
    return frame


def _orient(components: np.ndarray, scores: np.ndarray, variance: np.ndarray):
    """Point weight toward heavier states and the other axis toward renewable fuel."""
    person_at = FEATURES.index("person")
    renewable_at = FEATURES.index("re")
    weight_axis = int(np.argmax(np.abs(components[:, person_at])))
    renewable_axis = int(np.argmax(np.abs(components[:, renewable_at])))
    if weight_axis == renewable_axis:
        renewable_axis = 1 - weight_axis

    def flip(axis: int, feature: int) -> None:
        if components[axis, feature] < 0:
            components[axis] *= -1
            scores[:, axis] *= -1

    flip(weight_axis, person_at)
    flip(renewable_axis, renewable_at)
    loadings = pandas.DataFrame(
        {
            "weight": components[weight_axis],
            "renewable": components[renewable_axis],
        },
        index=list(FEATURES),
    )
    return loadings, scores[:, weight_axis], scores[:, renewable_axis], float(variance[weight_axis]), float(variance[renewable_axis]), components


def build_study() -> Study:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    btu = pandas.read_csv(BTU_PATH)
    indicators = pandas.read_csv(INDICATOR_PATH)
    carbon = pandas.read_csv(CO2_PATH)
    tables = {
        "CLTCB": _series(btu, "CLTCB"),
        "NGTCB": _series(btu, "NGTCB"),
        "PATCB": _series(btu, "PATCB"),
        "NUETB": _series(btu, "NUETB"),
        "RETCB": _series(btu, "RETCB"),
        "HYTCB": _series(btu, "HYTCB"),
        "WYTCB": _series(btu, "WYTCB"),
        "SOTCB": _series(btu, "SOTCB"),
        "BMTCB": _series(btu, "BMTCB"),
        "BFTCB": _series(btu, "BFTCB"),
        "WDTCB": _series(btu, "WDTCB"),
        "TETCB": _series(btu, "TETCB"),
        "ELISB": _series(btu, "ELISB"),
        "pop": _series(indicators, "TPOPP"),
        "TETPV": _series(indicators, "TETPV"),
        "co2": _series(carbon, "CDTPR"),
    }
    latest = _year_frame(tables, LATEST)
    earlier = _year_frame(tables, EARLIER)
    if len(latest) != 50 or len(earlier) != 50:
        raise RuntimeError(f"Expected 50 states, got {len(latest)} in {LATEST} and {len(earlier)} in {EARLIER}.")

    scaler = StandardScaler()
    fitted = scaler.fit_transform(latest.loc[:, list(FEATURES)])
    model = PCA(n_components=2)
    raw_scores = model.fit_transform(fitted)
    components = model.components_.copy()
    loadings, weight, renewable, weight_var, renewable_var, oriented = _orient(
        components, raw_scores, model.explained_variance_ratio_.copy()
    )
    if loadings.loc["person", "weight"] < 0.5 or loadings.loc["dollar", "weight"] < 0.4:
        raise RuntimeError(f"Weight axis is not energy use.\n{loadings}")
    if loadings.loc["coal", "weight"] < 0.25 or loadings.loc["re", "renewable"] < 0.75:
        raise RuntimeError(f"Axes are not coal-weight and renewable share.\n{loadings}")

    latest = latest.copy()
    earlier = earlier.copy()
    latest["weight"] = weight
    latest["renewable_score"] = renewable
    earlier_scaled = scaler.transform(earlier.loc[latest.index, list(FEATURES)])
    earlier_scores = earlier_scaled @ oriented.T
    weight_axis = int(np.argmax(np.abs(oriented[:, FEATURES.index("person")])))
    renewable_axis = int(np.argmax(np.abs(oriented[:, FEATURES.index("re")])))
    earlier.loc[latest.index, "weight"] = earlier_scores[:, weight_axis]
    earlier.loc[latest.index, "renewable_score"] = earlier_scores[:, renewable_axis]

    yearly_rows = []
    for year in range(EARLIER, LATEST + 1):
        frame = _year_frame(tables, year)
        frame["year"] = year
        yearly_rows.append(frame.loc[:, ["code", "name", "year", "ws", "re", "hydro", "bio"]])
    yearly = pandas.concat(yearly_rows, ignore_index=True)
    return Study(
        states=latest,
        earlier=earlier,
        yearly=yearly,
        loadings=loadings,
        weight_var=weight_var,
        renewable_var=renewable_var,
    )


def files_ready() -> bool:
    return BTU_PATH.exists() and INDICATOR_PATH.exists() and CO2_PATH.exists()


def _layout(height: int, *, top: int = 36) -> dict:
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT,
        font=dict(family="Barlow, sans-serif", color=INK, size=14),
        margin=dict(l=8, r=28, t=top, b=36),
        hoverlabel=dict(
            bgcolor=PANEL,
            bordercolor=RULE,
            font_size=13,
            font_family="Barlow, sans-serif",
            font_color=INK,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK, size=13)),
        dragmode=False,
    )


def _axes(
    figure: go.Figure,
    *,
    x_title: str = "",
    y_title: str = "",
    x_suffix: str = "",
    y_suffix: str = "",
) -> None:
    figure.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=MUTED, size=12),
        title=dict(text=x_title, font=dict(color=MUTED, size=13)),
        ticksuffix=x_suffix,
        automargin=True,
    )
    figure.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=INK, size=12),
        title=dict(text=y_title, font=dict(color=MUTED, size=13)),
        ticksuffix=y_suffix,
        automargin=True,
    )


def _share(value: float) -> str:
    return f"{value * 100:.1f}%"


def _tons(value: float) -> str:
    return f"{value:.1f}"


def _btu(value: float) -> str:
    return f"{value:,.0f}"


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _join(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _row(frame: pandas.DataFrame, code: str) -> pandas.Series:
    return frame.loc[code]


def piles_figure(study: Study) -> go.Figure:
    frame = study.states.sort_values("re", ascending=True)
    pieces = (
        ("coal", "Coal", "#b7a99a"),
        ("gas", "Natural gas", "#7eb6e0"),
        ("oil", "Petroleum", "#e04b45"),
        ("nuclear", "Nuclear", "#a06ad4"),
        ("hydro", "Hydro", TEAL),
        ("ws", "Wind and solar", GOLD),
        ("bio", "Biomass", CORAL),
        ("geo", "Geothermal", "#8fd0c4"),
    )
    covered = frame.loc[:, [column for column, _label, _color in pieces]].sum(axis=1)
    if float((covered - 1).abs().max()) > 0.02:
        raise RuntimeError("Fuel shares no longer add to the fuel burned in the state.")
    figure = go.Figure()
    for column, label, color in pieces:
        figure.add_trace(
            go.Bar(
                x=frame[column] * 100,
                y=frame["name"],
                orientation="h",
                name=label,
                marker_color=color,
                hovertemplate="%{y}<br>" + label + ": %{x:.1f}% of fuel burned<extra></extra>",
            )
        )
    figure.update_layout(**_layout(1080, top=78), barmode="stack")
    _axes(figure, x_title="Percent of fuel burned, 2024", x_suffix="%")
    figure.update_xaxes(range=[0, 100], dtick=20)
    return figure


def growth_figure(study: Study) -> go.Figure:
    figure = go.Figure()
    for code in LINE_CAST:
        group = study.yearly.loc[study.yearly["code"].eq(code)].sort_values("year")
        color = LINE_COLORS[code]
        figure.add_trace(
            go.Scatter(
                x=group["year"],
                y=group["ws"] * 100,
                mode="lines+markers",
                name=NAMES[code],
                line=dict(color=color, width=2.5, shape="spline", smoothing=0.7),
                marker=dict(size=6, color=color),
                hovertemplate=NAMES[code] + "<br>%{x}<br>Wind and solar: %{y:.1f}%<extra></extra>",
            )
        )
    figure.update_layout(**_layout(460, top=48))
    _axes(figure, x_title="Year", y_title="Wind and solar, percent of fuel burned", y_suffix="%")
    figure.update_xaxes(dtick=2)
    return figure


def petroleum_figure(study: Study) -> go.Figure:
    frame = study.states
    labeled = frame.loc[frame["code"].isin(("HI", "CA", "SD", "IA", "WA", "AK", "VT", "ME", "TX", "NY"))]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["re"] * 100,
            y=frame["oil"] * 100,
            mode="markers",
            name="State",
            marker=dict(size=11, color=GOLD, line=dict(color="#2a303a", width=1)),
            text=frame["name"],
            hovertemplate=(
                "%{text}<br>Renewable: %{x:.1f}%<br>Petroleum: %{y:.1f}%<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=labeled["re"] * 100,
            y=labeled["oil"] * 100,
            mode="text",
            text=labeled["name"],
            textposition="top center",
            textfont=dict(family="Barlow, sans-serif", size=12, color=INK),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    oil_median = float(frame["oil"].median()) * 100
    re_median = float(frame["re"].median()) * 100
    figure.add_hline(y=oil_median, line_dash="dot", line_color=TEAL, line_width=1.5)
    figure.add_vline(x=re_median, line_dash="dot", line_color=TEAL, line_width=1.5)
    figure.update_layout(**_layout(520, top=28))
    _axes(
        figure,
        x_title="Renewable share of fuel burned, 2024",
        y_title="Petroleum share of fuel burned, 2024",
        x_suffix="%",
        y_suffix="%",
    )
    return figure


def person_figure(study: Study) -> go.Figure:
    frame = study.states.sort_values("person", ascending=True)
    median = float(study.states["person"].median())
    figure = go.Figure(
        go.Bar(
            x=frame["person"],
            y=frame["name"],
            orientation="h",
            marker_color=GOLD,
            hovertemplate="%{y}<br>%{x:,.0f} million Btu per person<extra></extra>",
        )
    )
    figure.add_vline(x=median, line_dash="dot", line_color=TEAL, line_width=2)
    figure.add_annotation(
        x=median,
        y=1,
        yref="paper",
        text="Median",
        showarrow=False,
        yanchor="bottom",
        font=dict(family="Barlow, sans-serif", size=12, color=TEAL),
    )
    figure.update_layout(**_layout(980, top=28))
    _axes(figure, x_title="Million Btu per person, 2024")
    return figure


def loadings_figure(study: Study) -> go.Figure:
    order = list(reversed(FEATURES))
    labels = [FEATURE_LABELS[feature] for feature in order]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=labels,
            x=study.loadings.loc[order, "weight"],
            orientation="h",
            name="Weight",
            marker_color=GOLD,
            hovertemplate="%{y}<br>Weight: %{x:.2f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            y=labels,
            x=study.loadings.loc[order, "renewable"],
            orientation="h",
            name="Renewable share",
            marker_color=TEAL,
            hovertemplate="%{y}<br>Renewable share: %{x:.2f}<extra></extra>",
        )
    )
    figure.update_layout(**_layout(420, top=48), barmode="group")
    figure.update_xaxes(
        gridcolor=GRID,
        zeroline=True,
        zerolinecolor=RULE,
        zerolinewidth=1,
        tickfont=dict(color=MUTED),
        title=dict(text="Loading. No physical unit. Further right pulls a state that way.", font=dict(color=MUTED, size=13)),
    )
    figure.update_yaxes(tickfont=dict(color=INK, size=14), automargin=True)
    return figure


def _point(row: pandas.Series, column: str) -> float:
    value = float(row[column])
    if column == "re":
        return value * 100
    return value


def _display(frame: pandas.DataFrame, column: str) -> pandas.Series:
    if column == "re":
        return frame["re"] * 100
    return frame[column]


def _scatter(study: Study, x_column: str, y_column: str, x_title: str, y_title: str, *, paths: bool) -> go.Figure:
    latest = study.states
    earlier = study.earlier
    figure = go.Figure()
    if paths:
        for code, row in latest.iterrows():
            start = earlier.loc[code]
            cast = code in PATH_CAST
            figure.add_trace(
                go.Scatter(
                    x=[start["weight"], row["weight"]],
                    y=[_point(start, y_column), _point(row, y_column)],
                    mode="lines",
                    line=dict(color=GOLD if cast else RULE, width=2.4 if cast else 1),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        figure.add_trace(
            go.Scatter(
                x=earlier["weight"],
                y=_display(earlier, y_column),
                mode="markers",
                name="2005",
                marker=dict(size=8, color=PLOT, line=dict(color=MUTED, width=1.5)),
                text=earlier["name"],
                customdata=np.stack([earlier["re"] * 100, earlier["person"], earlier["co2"]], axis=1),
                hovertemplate=(
                    "%{text}, 2005<br>Renewable: %{customdata[0]:.1f}%"
                    "<br>%{customdata[1]:,.0f} million Btu per person"
                    "<br>%{customdata[2]:.1f} tons of CO2 per person<extra></extra>"
                ),
            )
        )
    figure.add_trace(
        go.Scatter(
            x=latest[x_column],
            y=_display(latest, y_column),
            mode="markers",
            name="2024" if paths else "State",
            marker=dict(size=11, color=GOLD, line=dict(color="#2a303a", width=1)),
            text=latest["name"],
            customdata=np.stack(
                [latest["re"] * 100, latest["coal"] * 100, latest["person"], latest["dollar"], latest["co2"]],
                axis=1,
            ),
            hovertemplate=(
                "%{text}<br>Renewable: %{customdata[0]:.1f}%"
                "<br>Coal: %{customdata[1]:.1f}%"
                "<br>%{customdata[2]:,.0f} million Btu per person"
                "<br>%{customdata[3]:.1f} thousand Btu per dollar"
                "<br>%{customdata[4]:.1f} tons of CO2 per person<extra></extra>"
            ),
        )
    )
    label_codes = set(PATH_CAST)
    if y_column == "co2":
        label_codes |= set(latest.nlargest(3, "co2")["code"]) | set(latest.nsmallest(3, "co2")["code"])
    elif not paths:
        label_codes |= set(latest.nlargest(4, "weight")["code"])
        label_codes |= set(latest.nsmallest(3, "weight")["code"])
        label_codes |= set(latest.nlargest(4, "re")["code"])
        label_codes |= {"CA", "NY", "TX"}
    labeled = latest.loc[latest["code"].isin(label_codes)]
    places = {
        "OR": "bottom right",
        "ME": "top left",
        "WA": "top right",
        "SD": "top right",
        "IA": "bottom right",
        "CA": "top right",
        "NY": "top right",
        "WY": "bottom left",
        "AK": "top left",
        "ND": "bottom left",
        "TX": "bottom right",
        "KS": "top left",
        "VT": "bottom right",
        "OK": "bottom left",
        "LA": "top right",
    }
    figure.add_trace(
        go.Scatter(
            x=labeled[x_column],
            y=_display(labeled, y_column),
            mode="text",
            text=labeled["name"],
            textposition=[places.get(code, "top center") for code in labeled["code"]],
            textfont=dict(family="Barlow, sans-serif", size=12, color=INK),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_vline(x=0, line_color=GRID, line_width=1)
    figure.update_layout(**_layout(620, top=48))
    figure.update_layout(margin=dict(l=72, r=36, t=48, b=64))
    _axes(
        figure,
        x_title=x_title,
        y_title=y_title,
        y_suffix="%" if y_column == "re" else "",
    )
    return figure


def map_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "re",
        "Weight score. 0 is a typical state.",
        "Renewable share of fuel burned",
        paths=False,
    )


def path_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "re",
        "Weight score. 0 is a typical state.",
        "Renewable share of fuel burned",
        paths=True,
    )


def forecast_table(study: Study) -> tuple[pandas.DataFrame, float]:
    yearly = study.yearly
    deltas = []
    for code in study.states.index:
        now = float(study.states.loc[code, "re"])
        then = float(yearly.loc[yearly["code"].eq(code) & yearly["year"].eq(PACE_FROM), "re"].iloc[0])
        deltas.append(now - then)
    typical = float(np.median(deltas))
    rows = []
    for code in FORECAST_CAST:
        now = float(study.states.loc[code, "re"])
        then = float(yearly.loc[yearly["code"].eq(code) & yearly["year"].eq(PACE_FROM), "re"].iloc[0])
        delta = now - then
        shrunk = 0.5 * delta + 0.5 * typical
        rows.append(
            {
                "code": code,
                "name": NAMES[code],
                "then": then,
                "now": now,
                "ahead": now + shrunk,
            }
        )
    frame = pandas.DataFrame(rows).sort_values("ahead", ascending=True)
    return frame, typical


def forecast_figure(study: Study) -> go.Figure:
    frame, _typical = forecast_table(study)
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=frame["name"],
            x=frame["now"] * 100,
            orientation="h",
            name=str(LATEST),
            marker_color=TEAL,
            hovertemplate="%{y}<br>" + str(LATEST) + ": %{x:.1f}%<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            y=frame["name"],
            x=frame["ahead"] * 100,
            orientation="h",
            name=str(AHEAD),
            marker_color=GOLD,
            hovertemplate="%{y}<br>" + str(AHEAD) + ": %{x:.1f}%<extra></extra>",
        )
    )
    figure.update_layout(**_layout(460, top=48), barmode="group")
    figure.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=MUTED),
        title=dict(text="Renewable share of fuel burned", font=dict(color=MUTED, size=13)),
        ticksuffix="%",
    )
    figure.update_yaxes(tickfont=dict(color=INK, size=14), automargin=True)
    return figure


def carbon_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "co2",
        "Weight score. 0 is a typical state.",
        "CO2, metric tons per person",
        paths=False,
    )


def _prose(key: str, default: str, css_class: str) -> None:
    from story import story_paragraph

    story_paragraph(key, default, css_class)


def _pile_kind(row: pandas.Series) -> str:
    if row["bio"] <= 0:
        return "biomass"
    if row["biofuel"] / row["bio"] >= 0.75:
        return "biofuel"
    if row["wood"] / row["bio"] >= 0.7:
        return "wood"
    return "biomass"


def _fossil(row: pandas.Series) -> float:
    if "fossil" in row.index:
        return float(row["fossil"])
    return float(row["coal"] + row["gas"] + row["oil"])


def ranking_copy(study: Study) -> str:
    states = study.states
    earlier = study.earlier
    top = [row["name"] for _, row in states.nlargest(5, "re").iterrows()]
    dakota = _row(states, "SD")
    california = _row(states, "CA")
    maine_then = _row(earlier, "ME")
    rank_label = _ordinal(int((states["re"] > california["re"]).sum()) + 1)
    return (
        f"The states at the top of this chart are the ones a renewable ranking would call green in {LATEST}: {top[0]}, {top[1]}, {top[2]}, {top[3]}, and {top[4]}. "
        f"California is the other name that word gets attached to, and on a share of fuel burned it is {rank_label}. "
        "A large state does not take this list by burning more of everything. "
        f"South Dakota leads, at {_share(dakota['re'])}, and coal, oil, and natural gas are still {_share(_fossil(dakota))} of what it burns. "
        f"Maine led the same list in {EARLIER}, at {_share(maine_then['re'])}, on wood. "
        "The top of the list moved. Under the new leader, fossil fuel is still the larger slice."
    )


def piles_copy(study: Study) -> str:
    states = study.states
    earlier = study.earlier
    south_dakota = _row(states, "SD")
    iowa = _row(states, "IA")
    maine = _row(states, "ME")
    washington = _row(states, "WA")
    iowa_then = _row(earlier, "IA")
    washington_then = _row(earlier, "WA")
    oregon = _row(states, "OR")
    idaho = _row(states, "ID")
    idaho_then = _row(earlier, "ID")
    return (
        f"The left side of each bar is coal, natural gas, petroleum, and nuclear. The right side is the renewable fuel. "
        f"Maine's lead in {EARLIER} was wood, and wood is still {_share(maine['bio'])} of the fuel it burns. "
        f"Washington and Oregon were already high because of dams. Washington's hydro share was {_share(washington_then['hydro'])} then and is {_share(washington['hydro'])} now, with wind and solar at {_share(washington['ws'])}. "
        f"Idaho was third in {EARLIER}, at {_share(idaho_then['re'])}, and it has slipped to {_share(idaho['re'])}. "
        f"South Dakota was already fifth, on {_pile_kind(south_dakota)}, and wind is the piece added since, {_share(south_dakota['ws'])}. "
        f"Oregon's renewable share rose to {_share(oregon['re'])} while its dam became a smaller part of the fuel. "
        f"Iowa was not on that {EARLIER} list. It arrived on {_pile_kind(iowa)} and wind, and coal fell from {_share(iowa_then['coal'])} to {_share(iowa['coal'])}. "
        "The wood and the dams were the starting point. The plains states are the climb, and the coal they gave up is the other half of it."
    )


def growth_copy(study: Study) -> str:
    yearly = study.yearly
    iowa_now = float(yearly.loc[yearly["code"].eq("IA") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    dakota_now = float(yearly.loc[yearly["code"].eq("SD") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    kansas_now = float(yearly.loc[yearly["code"].eq("KS") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    texas_now = float(yearly.loc[yearly["code"].eq("TX") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    washington_now = float(yearly.loc[yearly["code"].eq("WA") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    return (
        f"Wind is what got built after {EARLIER}. It was under 1% of the fuel in every state on this chart that year. "
        f"Iowa finishes at {_share(iowa_now)}, South Dakota at {_share(dakota_now)}, and Kansas at {_share(kansas_now)}. "
        "That is a real addition, about a tenth of the fuel, against a fossil share that is still most of the pile. "
        f"Washington ends at {_share(washington_now)}. The dam that put it on the {EARLIER} list is off this chart, which is why a state that was already green looks quiet here. "
        f"Texas is the name people use for wind, and wind is {_share(texas_now)} of the fuel Texas burns."
    )


def petroleum_copy(study: Study) -> str:
    states = study.states
    oil_median = float(states["oil"].median())
    gas_median = float(states["gas"].median())
    california = _row(states, "CA")
    hawaii = _row(states, "HI")
    dakota = _row(states, "SD")
    california_then = _row(study.earlier, "CA")
    return (
        "This chart is only two slices of the bar above. Coal, natural gas, and nuclear are the rest, which is why the two axes do not add to 100%. "
        f"If the climb had cleared the tank, South Dakota would sit low here. It has the highest renewable share, {_share(dakota['re'])}, and it still burns {_share(dakota['oil'])} petroleum. "
        f"California's renewable share rose from {_share(california_then['re'])} in {EARLIER} to {_share(california['re'])}, and petroleum is still {_share(california['oil'])} of its fuel. "
        "The ranking moved. The oil did not. "
        f"A typical state burns another {_share(gas_median)} as natural gas, on top of {_share(oil_median)} petroleum. "
        f"Hawaii, at {_share(hawaii['oil'])} petroleum, is the far case of a state that runs on oil."
    )


def person_copy(study: Study) -> str:
    states = study.states
    median = float(states["person"].median())
    dollar_median = float(states["dollar"].median())
    california = _row(states, "CA")
    new_york = _row(states, "NY")
    iowa = _row(states, "IA")
    wyoming = _row(states, "WY")
    heavy = states.nlargest(4, "person")
    heavy_bits = [f"{row['name']} at {_btu(row['person'])}" for _, row in heavy.iterrows()]
    return (
        "This is the check against reading a big state as a green state. "
        f"California uses {_btu(california['person'])} million Btu per person and New York {_btu(new_york['person'])}, against a typical {_btu(median)}. "
        f"Iowa is second on the renewable list and uses {_btu(iowa['person'])}, heavier than a typical state. "
        f"The long bars are {_join(heavy_bits)}, a large fuel pile next to a small population. "
        f"Per dollar of the economy, California uses {california['dollar']:.1f} thousand Btu and a typical state uses {dollar_median:.1f}. Wyoming uses {wyoming['dollar']:.1f}. "
        "Using less per person leaves California ninth on the renewable list. Leading that list leaves Iowa heavy."
    )


def fit_copy(study: Study) -> str:
    held = study.weight_var + study.renewable_var
    return (
        "The climb in the fuel mix and the amount of energy a state uses are separate facts. "
        "I put renewable share, coal share, energy per person, and energy per dollar on one ruler, each divided by its own spread. "
        f"Two patterns hold {held:.0%} of the differences among the states. "
        "Coal, energy per person, and energy per dollar pull together. The renewable share pulls on its own. "
        "A state can add wind and stay heavy. That is why the renewable list and the light-use list name different states."
    )


def map_copy(study: Study) -> str:
    states = study.states
    heavy = states.nlargest(3, "weight")
    light = states.nsmallest(3, "weight")
    california = _row(states, "CA")
    washington = _row(states, "WA")
    heavy_names = _join([row["name"] for _, row in heavy.iterrows()])
    light_names = _join([row["name"] for _, row in light.iterrows()])
    iowa = _row(states, "IA")
    return (
        f"{heavy_names} sit heavy and low on renewable share. They are the opposite of the climb. "
        f"Washington was already green in {EARLIER}, on hydro, and it is also light: {_share(washington['re'])} renewable and {_btu(washington['person'])} million Btu per person. "
        f"Iowa is up at {_share(iowa['re'])} and heavier than a typical state. "
        f"California is with the light states, {_btu(california['person'])} million Btu per person, and {_ordinal(int((states['re'] > california['re']).sum()) + 1)} on the renewable share. "
        f"The light end of the picture is {light_names}. Height is the fuel mix. Left to right is how much energy the economy uses."
    )


def path_copy(study: Study) -> str:
    states = study.states
    earlier = study.earlier
    iowa, iowa_then = _row(states, "IA"), _row(earlier, "IA")
    dakota, dakota_then = _row(states, "SD"), _row(earlier, "SD")
    kansas, kansas_then = _row(states, "KS"), _row(earlier, "KS")
    washington, washington_then = _row(states, "WA"), _row(earlier, "WA")
    maine, maine_then = _row(states, "ME"), _row(earlier, "ME")
    north_dakota, north_dakota_then = _row(states, "ND"), _row(earlier, "ND")
    return (
        f"South Dakota was already at {_share(dakota_then['re'])} renewable in {EARLIER}, on biofuel, and the path rises to {_share(dakota['re'])} while energy per person stays near {_btu(dakota['person'])}. "
        f"Iowa starts at {_share(iowa_then['re'])}. Coal falls from {_share(iowa_then['coal'])} to {_share(iowa['coal'])} on the way to {_share(iowa['re'])} renewable, and the fuel per person stays. "
        f"Kansas cuts coal from {_share(kansas_then['coal'])} to {_share(kansas['coal'])} and reaches {_share(kansas['re'])} renewable. "
        f"Washington hardly moves, {_share(washington_then['re'])} to {_share(washington['re'])}. It was the hydro state in {EARLIER} and it still is. "
        f"Maine led in {EARLIER}, at {_share(maine_then['re'])}, and it is at {_share(maine['re'])} now, still on wood. "
        f"North Dakota goes the other direction: {_btu(north_dakota_then['person'])} million Btu per person to {_btu(north_dakota['person'])}, with coal still at {_share(north_dakota['coal'])}."
    )


def carbon_copy(study: Study) -> str:
    states = study.states
    high = states.nlargest(3, "co2")
    low = states.nsmallest(3, "co2")
    iowa = _row(states, "IA")
    wyoming = _row(states, "WY")
    high_bits = [f"{row['name']} at {_tons(row['co2'])}" for _, row in high.iterrows()]
    low_bits = [f"{row['name']} at {_tons(row['co2'])}" for _, row in low.iterrows()]
    export = wyoming["export"]
    return (
        f"Iowa made the renewable climb and sits at {_tons(iowa['co2'])} tons of CO2 per person. "
        f"The low end is {_join(low_bits)}, the states that use less energy per person. "
        f"The high end is {_join(high_bits)}. "
        f"Wyoming sent about {_btu(export)} trillion Btu of electricity across the state line. The coal burned to make it, and the carbon, stay in Wyoming's account. "
        "The states that climbed the renewable list are not the low-carbon states."
    )


def board_copy(study: Study) -> str:
    return (
        "Renewable share in one column, coal plus oil plus natural gas in the next. "
        f"Maine, Washington, Idaho, and Oregon were the top of this list in {EARLIER}. "
        "South Dakota, Iowa, and Kansas are the climb since then. "
        "California is on the board because the word green gets attached to it. North Dakota and Wyoming are on it because they got heavier. "
        "The gold row is a typical state."
    )


def close_copy(study: Study) -> str:
    states = study.states
    earlier = study.earlier
    dakota, dakota_then = _row(states, "SD"), _row(earlier, "SD")
    iowa, iowa_then = _row(states, "IA"), _row(earlier, "IA")
    kansas = _row(states, "KS")
    california = _row(states, "CA")
    return (
        f"In {EARLIER} the green states in this file were Maine, Washington, Idaho, and Oregon, on wood and on dams. "
        f"South Dakota was already partway there, at {_share(dakota_then['re'])} on biofuel, and wind took it to {_share(dakota['re'])}. Coal, oil, and gas are still {_share(_fossil(dakota))}. "
        f"Iowa cut coal from {_share(iowa_then['coal'])} to {_share(iowa['coal'])}, and Kansas from {_share(_row(earlier, 'KS')['coal'])} to {_share(kansas['coal'])}. Fossil fuel is still {_share(_fossil(iowa))} in Iowa. "
        f"California's renewable share rose to {_share(california['re'])}, and petroleum is still {_share(california['oil'])}. "
        f"The {_tons(california['co2'])} tons of CO2 per person there come from using less energy per person. "
        "On every row of the board, coal, oil, and gas are still most of the fuel."
    )


def forecast_copy(study: Study) -> str:
    frame, typical = forecast_table(study)
    by_code = frame.set_index("code")
    dakota = by_code.loc["SD"]
    iowa = by_code.loc["IA"]
    maine = by_code.loc["ME"]
    california = by_code.loc["CA"]
    washington = by_code.loc["WA"]
    idaho = by_code.loc["ID"]
    return (
        f"I took each state's change in renewable share from {PACE_FROM} to {LATEST}. "
        f"A typical state moved {_share(typical)} over those nine years. I pulled each state's own change halfway toward that, and added it to {LATEST}. "
        f"The gold bar is {AHEAD} on that pace. "
        f"South Dakota would be at {_share(dakota['ahead'])}. Iowa would be at {_share(iowa['ahead'])}. "
        "Coal, oil, and gas would still be the larger part of the fuel in both, unless those fuels fall faster than this pace. "
        f"Maine led in {EARLIER} and was higher still in {PACE_FROM}, at {_share(maine['then'])}. This pace points it down, to {_share(maine['ahead'])}. "
        f"Idaho, third in {EARLIER}, points down too, to {_share(idaho['ahead'])}. "
        f"Washington stays near {_share(washington['ahead'])}. "
        f"California keeps climbing, to {_share(california['ahead'])}, and it would still sit behind South Dakota and Iowa. "
        "On the years these states just had, the climb does not arrive at the small fossil share from the opening."
    )


def breakdown_html(study: Study) -> str:
    states = study.states
    rows = [states.loc[code] for code in BOARD]
    median = pandas.Series(
        {
            "name": "Median state",
            "fossil": (states["coal"] + states["gas"] + states["oil"]).median(),
            "re": states["re"].median(),
            "coal": states["coal"].median(),
            "gas": states["gas"].median(),
            "oil": states["oil"].median(),
            "ws": states["ws"].median(),
            "bio": states["bio"].median(),
            "hydro": states["hydro"].median(),
            "person": states["person"].median(),
            "co2": states["co2"].median(),
        }
    )
    body = []
    for row in [*rows, median]:
        kind = "median" if row["name"] == "Median state" else ""
        cells = (
            html.escape(str(row["name"])),
            _share(float(row["re"])),
            _share(_fossil(row)),
            _share(float(row["ws"])),
            _share(float(row["bio"])),
            _share(float(row["hydro"])),
            _btu(float(row["person"])),
            _tons(float(row["co2"])),
        )
        tds = "".join(f"<td>{cell}</td>" for cell in cells)
        body.append(f'<tr class="{kind}">{tds}</tr>')
    headers = (
        "State",
        "Renewable",
        "Fossil",
        "Wind and solar",
        "Biomass",
        "Hydro",
        "Million Btu",
        "Tons CO2",
    )
    head = "".join(f"<th>{html.escape(label)}</th>" for label in headers)
    return (
        '<div class="energy-wrap"><table class="energy-board">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _chart(title: str, figure: go.Figure, caption: str) -> None:
    import streamlit as st

    st.markdown(f'<p class="chart-title">{html.escape(title)}</p>', unsafe_allow_html=True)
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False},
    )
    st.caption(caption)


def publish_energy() -> Study:
    study = build_study()
    published.write(ENERGY_PUBLISHED, ENERGY_VERSION, study)
    return study


def energy_page() -> None:
    import streamlit as st

    st.html('<p class="back"><a href="/">Home</a></p>')
    if not ENERGY_PUBLISHED.exists() and not files_ready():
        st.markdown(
            """
            <header class="mast">
              <p class="kicker">Energy</p>
              <h1>Have the green states switched?</h1>
            </header>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="deck">The page is waiting on the EIA files in <code>data/energy</code>. '
            "From this folder, run <code>.\\.venv\\Scripts\\python.exe cache_energy.py</code> and reload.</p>",
            unsafe_allow_html=True,
        )
        return

    study = _cached_study()
    st.markdown(
        f"""
        <header class="mast">
          <p class="kicker">Energy, {EARLIER} to {LATEST}</p>
          <h1>{TITLE}</h1>
        </header>
        """,
        unsafe_allow_html=True,
    )
    _prose(
        "energy_deck",
        "A state gets called green for two reasons I keep hearing. It tops a renewable ranking, or it is California. "
        "I want to know whether that means the state has switched off coal, oil, and natural gas. "
        "Switched, here, means those three have become a small share of the fuel the state burns, "
        "and the carbon charged to each person has come down with them. "
        "A high renewable share can be wind turbines built since 2005, a dam that was already standing, "
        "ethanol in the gasoline, or wood burned for heat. "
        "A state can also use less energy per person while the fuel mix stays the same. "
        f"This is the Energy Information Administration's state energy accounts, final {LATEST}, with {EARLIER} set next to it. "
        "A share is that fuel divided by the coal, natural gas, petroleum, nuclear, and renewable fuel burned inside the state. "
        "Electricity that leaves the state stays on the books of the state that burned the fuel.",
        "deck",
    )
    st.markdown('<p class="section-label">The whole fuel pile</p>', unsafe_allow_html=True)
    _chart(
        "Every fuel burned in the state",
        piles_figure(study),
        "Each bar is 100% of the coal, natural gas, petroleum, nuclear, and renewable fuel burned in the state in 2024. Highest renewable share at the top.",
    )
    _prose("energy_ranking", ranking_copy(study), "chapter")
    _prose("energy_piles", piles_copy(study), "chapter")

    st.markdown('<p class="section-label">What actually grew</p>', unsafe_allow_html=True)
    _chart(
        "Wind and solar since 2005",
        growth_figure(study),
        "Share of all fuel burned in the state, not share of electricity. Hydro is not on this chart.",
    )
    _prose("energy_growth", growth_copy(study), "chapter")

    st.markdown('<p class="section-label">The fuel still in the tank</p>', unsafe_allow_html=True)
    _chart(
        "Petroleum against the renewable share",
        petroleum_figure(study),
        "Each dot is a state in 2024. The two shares do not add to 100%. Coal, natural gas, and nuclear are the rest of the fuel. Dotted lines are the median state.",
    )
    _prose("energy_oil", petroleum_copy(study), "chapter")

    st.markdown('<p class="section-label">How much energy</p>', unsafe_allow_html=True)
    _chart(
        "Energy per person",
        person_figure(study),
        "Million Btu per person, from the consumption total. The dotted line is the median state.",
    )
    _prose("energy_weight", person_copy(study), "chapter")

    st.markdown(
        '<hr class="part-break">'
        '<p class="part-title">Two ways a state can differ</p>',
        unsafe_allow_html=True,
    )
    _prose("energy_fit", fit_copy(study), "chapter")
    _chart(
        "What moves together",
        loadings_figure(study),
        "The number on the axis is a loading, not a percent and not a Btu. Gold is the weight combination: energy per person, energy per dollar, and coal. Teal is the renewable share. A bar to the right pulls a state that way.",
    )
    _chart(
        "Fifty states, two combinations",
        map_figure(study),
        "Horizontal position is a score with no unit of its own. Zero is a typical state. Further right means more energy per person, more energy per dollar, and a larger coal share. Vertical position is the renewable share of fuel burned.",
    )
    _prose("energy_map", map_copy(study), "chapter")

    st.markdown(
        '<hr class="part-break">'
        '<p class="part-title">From 2005 to 2024</p>',
        unsafe_allow_html=True,
    )
    _chart(
        "Who moved",
        path_figure(study),
        "Open dots are 2005. Gold dots are 2024. The horizontal score is the same weight score as the chart above: zero is a typical state, and right is a heavier economy. The vertical number is the renewable share of fuel burned.",
    )
    _prose("energy_path", path_copy(study), "chapter")

    st.markdown('<p class="section-label">Where the carbon sits</p>', unsafe_allow_html=True)
    _chart(
        "CO2 per person against the weight",
        carbon_figure(study),
        "Horizontal position is the weight score from the charts above. Vertical position is metric tons of CO2 per person from fuel burned in the state.",
    )
    _prose("energy_carbon", carbon_copy(study), "chapter")
    st.markdown(
        '<hr class="part-break">'
        '<p class="part-title">The same states, side by side</p>',
        unsafe_allow_html=True,
    )
    _prose("energy_board", board_copy(study), "chapter")
    st.markdown(breakdown_html(study), unsafe_allow_html=True)
    _prose("energy_close", close_copy(study), "chapter")
    st.markdown(
        '<hr class="part-break">'
        '<p class="part-title">If the last nine years happened again</p>',
        unsafe_allow_html=True,
    )
    _chart(
        "Renewable share in 2024, and in 2033 on the recent pace",
        forecast_figure(study),
        "Teal is 2024. Gold is 2033 if the change since 2015 happens once more, pulled halfway toward a typical state.",
    )
    _prose("energy_forecast", forecast_copy(study), "chapter")


def _cached_study() -> Study:
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _load(stamp: int, version: int) -> Study:
        saved = published.read(ENERGY_PUBLISHED, version)
        if saved is not None:
            return saved
        return publish_energy()

    stamp = ENERGY_PUBLISHED.stat().st_mtime_ns if ENERGY_PUBLISHED.exists() else 0
    return _load(stamp, ENERGY_VERSION)


if __name__ == "__main__":
    import energy

    ready = energy.publish_energy()
    print(ranking_copy(ready))
    print("---")
    print(piles_copy(ready))
    print("---")
    print(growth_copy(ready))
    print("---")
    print(petroleum_copy(ready))
    print("---")
    print(person_copy(ready))
    print("---")
    print(fit_copy(ready))
    print(ready.loadings.round(3))
    print(ready.weight_var, ready.renewable_var)
    print("---")
    print(map_copy(ready))
    print("---")
    print(path_copy(ready))
    print("---")
    print(carbon_copy(ready))
    print("---")
    print(board_copy(ready))
    print("---")
    print(close_copy(ready))
    print("---")
    print(forecast_copy(ready))
