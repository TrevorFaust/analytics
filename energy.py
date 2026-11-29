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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "energy"
BTU_PATH = DATA / "use_all_btu.csv"
INDICATOR_PATH = DATA / "energy_indicators.csv"
CO2_PATH = DATA / "co2_all.csv"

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
BOARD = ("SD", "IA", "ME", "WA", "CA", "NY", "TX", "WY", "ND", "AK")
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
    frame["hydro"] = frame["HYTCB"] / frame["stack"]
    frame["ws"] = (frame["WYTCB"] + frame["SOTCB"]) / frame["stack"]
    frame["bio"] = frame["BMTCB"] / frame["stack"]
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


def _axes(figure: go.Figure, *, x_title: str = "", y_title: str = "") -> None:
    figure.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=MUTED, size=12),
        title=dict(text=x_title, font=dict(color=MUTED, size=13)),
        automargin=True,
    )
    figure.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=INK, size=12),
        title=dict(text=y_title, font=dict(color=MUTED, size=13)),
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


def ranking_figure(study: Study) -> go.Figure:
    frame = study.states.sort_values("re", ascending=True)
    median = float(study.states["re"].median())
    figure = go.Figure(
        go.Bar(
            x=frame["re"] * 100,
            y=frame["name"],
            orientation="h",
            marker_color=GOLD,
            hovertemplate="%{y}<br>Renewable share: %{x:.1f}%<extra></extra>",
        )
    )
    figure.add_vline(x=median * 100, line_dash="dot", line_color=TEAL, line_width=2)
    figure.add_annotation(
        x=median * 100,
        y=1,
        yref="paper",
        text="Median",
        showarrow=False,
        yanchor="bottom",
        font=dict(family="Barlow, sans-serif", size=12, color=TEAL),
    )
    figure.update_layout(**_layout(980, top=28))
    _axes(figure, x_title="Renewable share of fuel burned, 2024")
    figure.update_xaxes(range=[0, float(frame["re"].max()) * 100 + 6])
    return figure


def piles_figure(study: Study) -> go.Figure:
    frame = study.states.sort_values("re", ascending=True)
    figure = go.Figure()
    piles = (
        ("hydro", "Hydro", TEAL),
        ("ws", "Wind and solar", GOLD),
        ("bio", "Biomass", CORAL),
    )
    for column, label, color in piles:
        figure.add_trace(
            go.Bar(
                x=frame[column] * 100,
                y=frame["name"],
                orientation="h",
                name=label,
                marker_color=color,
                hovertemplate="%{y}<br>" + label + ": %{x:.1f}%<extra></extra>",
            )
        )
    figure.update_layout(**_layout(980, top=48), barmode="stack")
    _axes(figure, x_title="Share of fuel burned, 2024")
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
    _axes(figure, x_title="Year", y_title="Wind and solar, share of fuel burned")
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
    _axes(figure, x_title="Renewable share, 2024", y_title="Petroleum share, 2024")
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
        title=dict(text="Pull on that combination", font=dict(color=MUTED, size=13)),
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
    _axes(figure, x_title=x_title, y_title=y_title)
    return figure


def map_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "re",
        "Weight, 2024. Right is a heavier economy.",
        "Renewable share",
        paths=False,
    )


def path_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "re",
        "Weight. Right is a heavier economy.",
        "Renewable share",
        paths=True,
    )


def carbon_figure(study: Study) -> go.Figure:
    return _scatter(
        study,
        "weight",
        "co2",
        "Weight, 2024. Right is a heavier economy.",
        "Metric tons of CO2 per person, 2024",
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
    top = states.nlargest(5, "re")
    bottom = states.nsmallest(3, "re")
    california = _row(states, "CA")
    rank = int((states["re"] > california["re"]).sum()) + 1
    rank_label = _ordinal(rank)
    median = float(states["re"].median())
    dakota = _row(states, "SD")
    leaders = [f"{row['name']} at {_share(row['re'])}" for _, row in top.iterrows()]
    trailers = [f"{row['name']} at {_share(row['re'])}" for _, row in bottom.iterrows()]
    return (
        f"The bar is the renewable share in {LATEST}. The dotted line is the median state, at {_share(median)}. "
        "Half the states sit under it. "
        f"The long bars are {leaders[0]}, then {leaders[1]}, {leaders[2]}, {leaders[3]}, and {leaders[4]}. "
        "If green means the top of this list, those five are the green states. "
        f"California is the other way the word gets used. It sits at {_share(california['re'])}, {rank_label} of 50, "
        "on the long side of the median and well short of South Dakota. "
        f"The short end is {_join(trailers)}. "
        f"South Dakota's renewable share is {_share(dakota['re'])}, "
        f"so {_share(_fossil(dakota))} of its fuel is still coal, oil, and natural gas. "
        "The next chart splits the long bars into what that renewable share actually is."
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
    return (
        "Teal is hydro. Gold is wind and solar. Orange is biomass: biofuel, plus wood and waste. "
        f"South Dakota's {_share(south_dakota['re'])} splits into {_share(south_dakota['bio'])} biomass, "
        f"{_share(south_dakota['ws'])} wind and solar, and {_share(south_dakota['hydro'])} hydro. "
        f"Almost all of that biomass is {_pile_kind(south_dakota)}, the ethanol in the fuel supply. "
        f"Iowa is the same shape, {_share(iowa['bio'])} {_pile_kind(iowa)} and {_share(iowa['ws'])} wind and solar. "
        f"Maine's renewable fuel is {_share(maine['bio'])} {_pile_kind(maine)}, "
        f"with wind and solar at {_share(maine['ws'])}. "
        f"Washington is the teal bar: {_share(washington['hydro'])} hydro and {_share(washington['ws'])} wind and solar. "
        f"In {EARLIER}, Washington's hydro share was already {_share(washington_then['hydro'])}, "
        f"and its wind and solar were {_share(washington_then['ws'])}. "
        f"Iowa's wind and solar that year were {_share(iowa_then['ws'])}. "
        "Those dams were already in the 2005 numbers. The turbines show up in the years after. "
        "Four states at the top of one list, and the bar is a different fuel in each of them."
    )


def growth_copy(study: Study) -> str:
    yearly = study.yearly
    iowa_now = float(yearly.loc[yearly["code"].eq("IA") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    iowa_then = float(yearly.loc[yearly["code"].eq("IA") & yearly["year"].eq(EARLIER), "ws"].iloc[0])
    dakota_now = float(yearly.loc[yearly["code"].eq("SD") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    kansas_now = float(yearly.loc[yearly["code"].eq("KS") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    texas_now = float(yearly.loc[yearly["code"].eq("TX") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    washington_now = float(yearly.loc[yearly["code"].eq("WA") & yearly["year"].eq(LATEST), "ws"].iloc[0])
    return (
        "These lines are only the gold piece from the last chart, wind and solar, from 2005 to 2024. Hydro is off on purpose. "
        f"Every line starts on the floor. In {EARLIER} the share was under 1% in all seven of these states. "
        f"Iowa rises from {_share(iowa_then)} to {_share(iowa_now)}. "
        f"South Dakota finishes at {_share(dakota_now)} and Kansas at {_share(kansas_now)}. "
        "That climb is the new build, and it is about a tenth of the fuel. "
        f"Texas is the state people point to for wind. Its line ends at {_share(texas_now)}. "
        "Wind and solar make electricity, and electricity is one part of the coal, gas, oil, and renewable fuel in the denominator. "
        f"Washington ends at {_share(washington_now)}. "
        "The dam that carries Washington's renewable share is off this chart. "
        "Petroleum in a typical state is more than a third of the fuel. These lines level off around a tenth."
    )


def petroleum_copy(study: Study) -> str:
    states = study.states
    oil_median = float(states["oil"].median())
    gas_median = float(states["gas"].median())
    california = _row(states, "CA")
    hawaii = _row(states, "HI")
    dakota = _row(states, "SD")
    re_median = float(states["re"].median())
    return (
        "Each dot is a state. Right is a higher renewable share. Up is a higher petroleum share. "
        f"The dotted lines cross at the median, {_share(re_median)} renewable and {_share(oil_median)} petroleum. "
        f"The cloud sits up around that {_share(oil_median)} line. "
        f"South Dakota, farthest to the right at {_share(dakota['re'])} renewable, still burns {_share(dakota['oil'])} petroleum. "
        f"California sits at {_share(california['re'])} renewable and {_share(california['oil'])} petroleum. "
        "The cars and the trucks are still the largest slice there. "
        f"Hawaii is the dot by itself at the top, {_share(hawaii['oil'])} petroleum. The islands run their power and their fuel on oil. "
        f"Natural gas is the other large fossil slice. A typical state burns {_share(gas_median)} of its fuel as gas. "
        "The renewable share can rise, and the tank stays full."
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
        "A million Btu is about eight gallons of gasoline. Each bar is every fuel charged to one person in 2024. "
        f"The dotted line is the median, {_btu(median)}. "
        f"New York is {_btu(new_york['person'])} and California is {_btu(california['person'])}, both with the short bars. "
        f"The long bars are {_join(heavy_bits)}. "
        "A large fuel pile next to a small population. "
        f"Iowa is second on the renewable list and the bar is {_btu(iowa['person'])}, on the heavy side of the median. "
        "The green ranking and the light-use ranking pick different states. "
        f"Per dollar of real GDP, the median state uses {dollar_median:.1f} thousand Btu. "
        f"California uses {california['dollar']:.1f}. Wyoming uses {wyoming['dollar']:.1f}. "
        "California's low number is per person. Per dollar of the economy, it sits with the middle of the country."
    )


def fit_copy(study: Study) -> str:
    held = study.weight_var + study.renewable_var
    return (
        "The charts so far kept two facts apart: which fuel, and how much of it. "
        "I put four numbers on one ruler for 2024: the renewable share, the coal share, energy per person, and energy per dollar of real GDP. "
        "Each one is divided by its own spread, so a gap in coal and a gap in energy per person can be compared. "
        f"Two combinations hold {held:.0%} of the differences among the 50 states. "
        f"Gold is the first, and it holds {study.weight_var:.0%}. Energy per person, energy per dollar, and coal all point the same way. "
        "A heavy coal state is heavy on all three. "
        f"Teal is the second, and it holds {study.renewable_var:.0%}. The tall teal bar is the renewable share. "
        "Coal points the other way, and that bar is short. "
        "A high renewable share can sit on a heavy economy. The scatter draws the two scores."
    )


def map_copy(study: Study) -> str:
    states = study.states
    heavy = states.nlargest(3, "weight")
    light = states.nsmallest(3, "weight")
    high = states.nlargest(3, "renewable_score")
    california = _row(states, "CA")
    washington = _row(states, "WA")
    heavy_names = _join([row["name"] for _, row in heavy.iterrows()])
    light_names = _join([row["name"] for _, row in light.iterrows()])
    high_names = _join([f"{row['name']} ({_share(row['re'])} renewable)" for _, row in high.iterrows()])
    iowa = _row(states, "IA")
    return (
        "The vertical line is a typical state on the weight combination. Right means more energy per person, more energy per dollar, and more coal. "
        "Up is the renewable share from the first chart, in percent, so the top of this picture is the top of that list. "
        f"The heavy end is {heavy_names}, far right and low. "
        f"The light end is {light_names}. "
        f"Washington is light and still high, at {_share(washington['re'])} renewable and {_btu(washington['person'])} million Btu per person, "
        "and that height is the hydro from the stacked bars. "
        f"California is light too, at {_btu(california['person'])} million Btu per person, "
        f"and {_ordinal(int((states['re'] > california['re']).sum()) + 1)} on the renewable share at {_share(california['re'])}. "
        f"Iowa is up, at {_share(iowa['re'])}, and to the right of the line: high on the ranking, heavier than a typical state. "
        f"The high dots are {high_names}."
    )


def path_copy(study: Study) -> str:
    states = study.states
    earlier = study.earlier
    iowa, iowa_then = _row(states, "IA"), _row(earlier, "IA")
    dakota, dakota_then = _row(states, "SD"), _row(earlier, "SD")
    kansas, kansas_then = _row(states, "KS"), _row(earlier, "KS")
    washington, washington_then = _row(states, "WA"), _row(earlier, "WA")
    wyoming, wyoming_then = _row(states, "WY"), _row(earlier, "WY")
    north_dakota, north_dakota_then = _row(states, "ND"), _row(earlier, "ND")
    return (
        f"The open dot is {EARLIER}, scored on the {LATEST} weight combination. The gold dot is {LATEST}. "
        "Up is a rise in the renewable share. Left is a lighter economy. "
        f"South Dakota moves almost straight up, from {_share(dakota_then['re'])} renewable to {_share(dakota['re'])}. "
        f"Energy per person goes from {_btu(dakota_then['person'])} to {_btu(dakota['person'])}. "
        "The state added biofuel and wind, and the economy stayed heavy. "
        f"Iowa moves up and to the left. The renewable share goes from {_share(iowa_then['re'])} to {_share(iowa['re'])}. "
        f"Coal falls from {_share(iowa_then['coal'])} to {_share(iowa['coal'])}. "
        f"Energy per person stays near {_btu(iowa['person'])}, from {_btu(iowa_then['person'])} in {EARLIER}. "
        "Coal fell. The amount per person held. "
        f"Kansas climbs the same way, {_share(kansas_then['re'])} to {_share(kansas['re'])} renewable, "
        f"coal from {_share(kansas_then['coal'])} to {_share(kansas['coal'])}. "
        f"Washington barely leaves its spot. The renewable share goes from {_share(washington_then['re'])} to {_share(washington['re'])}, "
        f"and hydro slips from {_share(washington_then['hydro'])} to {_share(washington['hydro'])}. "
        f"It was already the hydro state in {EARLIER}. "
        f"Wyoming's coal share falls from {_share(wyoming_then['coal'])} to {_share(wyoming['coal'])}, and the dot stays at the heavy end. "
        f"North Dakota moves right: {_btu(north_dakota_then['person'])} million Btu per person in {EARLIER}, "
        f"{_btu(north_dakota['person'])} in {LATEST}, with the renewable share only up to {_share(north_dakota['re'])}. "
        "The new fuel moved states up the chart. The heavy states are still on the right."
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
        "Carbon was left out of the combinations, so this chart can check them. "
        "Horizontal position is the same weight score. Height is metric tons of CO2 per person from fuel burned in the state. "
        "If the renewable climb were a switch off fossil fuels, the states at the top of the last chart would sit low here. "
        f"Iowa is at {_tons(iowa['co2'])} tons. "
        f"The high end of this chart is the heavy end of the last one: {_join(high_bits)} tons per person. "
        f"The low end is {_join(low_bits)}, the short bars on the energy-per-person chart. "
        f"Wyoming sent about {_btu(export)} trillion Btu of electricity across the state line. "
        "The consumption total takes that exported power out. The coal burned to make it, and the carbon, stay in Wyoming's account. "
        "The file counts fuel burned inside the state line."
    )


def board_copy(study: Study) -> str:
    return (
        "The charts walked one piece at a time. This board puts the states the story kept using onto one row each, for 2024. "
        "Fossil fuels are coal, oil, and natural gas added together. "
        "Switched, from the opening, would be a small fossil share and a small carbon number. "
        "The gold row is the median state."
    )


def close_copy(study: Study) -> str:
    states = study.states
    dakota = _row(states, "SD")
    iowa = _row(states, "IA")
    california = _row(states, "CA")
    new_york = _row(states, "NY")
    washington = _row(states, "WA")
    return (
        f"South Dakota leads the renewable share at {_share(dakota['re'])} and still burns {_share(_fossil(dakota))} as coal, oil, and gas. "
        f"Iowa is next on that share, at {_share(iowa['re'])}, with {_share(_fossil(iowa))} fossil and {_tons(iowa['co2'])} tons of CO2 per person. "
        f"California is at {_share(california['re'])} renewable, {_btu(california['person'])} million Btu per person, and {_tons(california['co2'])} tons. "
        f"New York is lower on the renewable share, {_share(new_york['re'])}, and light on the same scale: "
        f"{_btu(new_york['person'])} million Btu and {_tons(new_york['co2'])} tons. "
        f"Washington is the row that is both lighter than the median and high on renewable share, "
        f"{_share(washington['re'])} and {_tons(washington['co2'])} tons. That renewable share was already hydro in {EARLIER}. "
        "The wind got built. On the growth chart it tops out near a tenth of the fuel. "
        "Fossil fuels are still most of the fuel in every state on this board, South Dakota included. "
        "A renewable ranking and a finished switch off coal, oil, and gas are two different results."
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


def energy_page() -> None:
    import streamlit as st

    st.html('<p class="back"><a href="/">Home</a></p>')
    if not files_ready():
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

    stamp = BTU_PATH.stat().st_mtime_ns + INDICATOR_PATH.stat().st_mtime_ns + CO2_PATH.stat().st_mtime_ns
    study = _cached_study(stamp)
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
    st.markdown('<p class="section-label">The renewable list</p>', unsafe_allow_html=True)
    _chart(
        "Renewable share of the fuel burned",
        ranking_figure(study),
        "Fifty states, 2024. The District of Columbia is out. The dotted line is the median state.",
    )
    _prose("energy_ranking", ranking_copy(study), "chapter")

    st.markdown('<p class="section-label">What the list is made of</p>', unsafe_allow_html=True)
    _chart(
        "Hydro, wind and solar, biomass",
        piles_figure(study),
        "Same order as the list above. Geothermal is the sliver left off the stack. Hover a bar for the share.",
    )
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
        "Each dot is a state in 2024. Dotted lines are the median renewable share and the median petroleum share.",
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
        "Gold is the weight combination. Teal is the renewable combination. A bar to the right pulls a state that way. A bar to the left pulls the other way.",
    )
    _chart(
        "Fifty states, two combinations",
        map_figure(study),
        "The vertical line is a typical state on the weight score. Hover a dot for the shares, energy per person, energy per dollar, and CO2 per person.",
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
        "Open dots are 2005, scored on the 2024 combinations. Gold dots are 2024. The brighter lines are the states named in the story.",
    )
    _prose("energy_path", path_copy(study), "chapter")

    st.markdown('<p class="section-label">Where the carbon sits</p>', unsafe_allow_html=True)
    _chart(
        "CO2 per person against the weight",
        carbon_figure(study),
        "Carbon was not one of the four measurements in the combinations. Metric tons per person, from fuel burned in the state.",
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


def _cached_study(stamp: int) -> Study:
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _load(_stamp: int) -> Study:
        return build_study()

    return _load(stamp)


if __name__ == "__main__":
    ready = build_study()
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
