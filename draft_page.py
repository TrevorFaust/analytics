"""Does waiting on a quarterback beat a league that drafts the board?

The rule was written before the leagues were scored. One team waits until
round 10. The other eleven take the consensus board. The page walks the
naive split, then the frozen test, then 2025 with the same rule.
"""

from __future__ import annotations

import html

import pandas
import plotly.graph_objects as go
import streamlit as st

import draft

GOLD = "#e6b325"
CREAM = "#f3efe4"
INK = "#d9d3c5"
RED = "#d6453d"
BLUE = "#8eb8c4"
GRID = "#2c3529"
CHART = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def chart_layout(height: int) -> dict:
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Barlow, sans-serif", color=CREAM, size=14),
        margin=dict(l=56, r=28, t=28, b=8),
        hoverlabel=dict(
            bgcolor="#21242b",
            bordercolor="#5c6b54",
            font=dict(color=CREAM, size=14, family="Barlow, sans-serif"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=CREAM)),
        barmode="group",
    )


def axis() -> dict:
    return dict(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK), title=None)


def pts(value: float) -> str:
    return f"{value:.1f}"


def signed(value: float) -> str:
    return f"{value:+.1f}"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def p_text(value: float | None) -> str:
    if value is None:
        return "not run"
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3f}"


def claim(text: str, *, key: str) -> None:
    from story import story_paragraph

    story_paragraph(key, text, "reading")


def walk(text: str, *, key: str) -> None:
    from story import story_paragraph

    story_paragraph(key, text, "chapter")


def section(label: str) -> None:
    st.markdown(f'<p class="section-label">{html.escape(label)}</p>', unsafe_allow_html=True)


def chart_heading(title: str) -> None:
    st.markdown(f'<p class="chart-title">{html.escape(title)}</p>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_study(mtime: float) -> dict:
    bundle = draft.load_bundle()
    if bundle is None:
        raise FileNotFoundError("Saved draft study is missing.")
    return bundle


def naive_figure(naive: dict) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=["First QB in rounds 1-4", "First QB in round 8 or later"],
            y=[naive["early"], naive["late"]],
            marker_color=[GOLD, BLUE],
            hovertemplate="%{x}<br>%{y:.1f} starter points<extra></extra>",
        )
    )
    layout = chart_layout(360)
    layout["margin"] = dict(l=56, r=28, t=28, b=8)
    fig.update_layout(**layout, showlegend=False, yaxis=axis(), xaxis=axis())
    low = min(naive["early"], naive["late"]) - 30
    high = max(naive["early"], naive["late"]) + 20
    fig.update_yaxes(range=[low, high])
    return fig


def season_figure(seasons: pandas.DataFrame, hold: pandas.DataFrame) -> go.Figure:
    colors = [GOLD if gap >= 0 else RED for gap in seasons["gap"]]
    fig = go.Figure(
        go.Bar(
            x=seasons["season"].astype(str),
            y=seasons["gap"],
            marker_color=colors,
            name="2015-2024",
            hovertemplate="%{x}<br>%{y:+.1f} points vs the other 11<extra></extra>",
        )
    )
    if not hold.empty:
        fig.add_bar(
            x=hold["season"].astype(str),
            y=hold["gap"],
            marker_color=BLUE,
            name="2025, same rule",
            hovertemplate="%{x}<br>%{y:+.1f} points vs the other 11<extra></extra>",
        )
    fig.add_hline(y=0, line_color=CREAM, line_width=1)
    fig.update_layout(**chart_layout(400), showlegend=False, yaxis=axis(), xaxis=axis())
    return fig


def slot_figure(leagues: pandas.DataFrame) -> go.Figure:
    slots = leagues.groupby("slot", as_index=False)["gap"].mean()
    colors = [GOLD if gap >= 0 else RED for gap in slots["gap"]]
    fig = go.Figure(
        go.Bar(
            x=slots["slot"].astype(str),
            y=slots["gap"],
            marker_color=colors,
            hovertemplate="Pick %{x}<br>%{y:+.1f} points vs the other 11<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color=CREAM, line_width=1)
    fig.update_layout(**chart_layout(360), showlegend=False, yaxis=axis(), xaxis=axis())
    fig.update_xaxes(title_text="Draft slot")
    return fig


def playoff_figure(seasons: pandas.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=seasons["season"].astype(str),
            y=seasons["playoff_rate"] * 100,
            marker_color=GOLD,
            hovertemplate="%{x}<br>%{y:.1f}% of waiting teams made the top 6<extra></extra>",
        )
    )
    fig.add_hline(y=50, line_color=CREAM, line_dash="dot", line_width=1)
    fig.update_layout(**chart_layout(360), showlegend=False, yaxis=axis(), xaxis=axis())
    fig.update_yaxes(range=[0, 100])
    return fig


def season_table(seasons: pandas.DataFrame) -> pandas.DataFrame:
    shown = seasons.copy()
    shown["Season"] = shown["season"].astype(int)
    shown["Waiting team"] = shown["strategy_points"].map(pts)
    shown["Other 11"] = shown["league_points"].map(pts)
    shown["Gap"] = shown["gap"].map(signed)
    shown["Playoffs"] = shown["playoff_rate"].map(pct)
    shown["Chalk QB round"] = shown["chalk_qb_round"].map(lambda value: f"{value:.1f}")
    return shown[["Season", "Waiting team", "Other 11", "Gap", "Playoffs", "Chalk QB round"]]


def draft_page() -> None:
    st.html('<p class="back"><a href="/">Home</a></p>')
    if not draft.PUBLISHED.exists():
        st.markdown(
            """
            <header class="mast">
              <p class="kicker">Football</p>
              <h1>Does waiting on a quarterback beat the board?</h1>
            </header>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="deck">The page is waiting on the saved draft study. From this folder, run '
            "<code>.\\.venv\\Scripts\\python.exe cache_draft.py</code> and reload.</p>",
            unsafe_allow_html=True,
        )
        return

    study = cached_study(draft.PUBLISHED.stat().st_mtime)
    main = study["main"]
    hold = study["hold"]
    rule = study["rule"]
    seasons = main["seasons"]
    best = seasons.loc[seasons["gap"].idxmax()]
    worst = seasons.loc[seasons["gap"].idxmin()]
    years_up = int((seasons["gap"] > 0).sum())
    naive = main["naive"]
    naive_gap = naive["early"] - naive["late"]

    st.markdown(
        f"""
        <header class="mast">
          <p class="kicker">Football, {rule["main_seasons"][0]} to {rule["hold_season"]}</p>
          <h1>Does waiting on a quarterback beat the board?</h1>
        </header>
        """,
        unsafe_allow_html=True,
    )
    walk(
        "Every draft season somebody says wait on quarterback. Leave the early picks for running backs and receivers, "
        "and take a quarterback when the room is already full. The other advice is the board itself. Take whoever the mock drafts are taking, "
        "and if a quarterback is sitting there in the third, take him. I wanted one rule, written down before I ran anything, "
        "and a straight test of whether that rule beats a 12-team league that just follows ADP.",
        key="draft_deck",
    )
    walk(
        f"The league is 12 teams, PPR, snake draft, 13 rounds of quarterbacks, running backs, receivers, and tight ends. "
        f"Kickers and defenses stay out. Starter points from weeks 1 through 14 decide the season, and the top 6 in points make the playoffs. "
        f"The waiting team does not take a quarterback before round {rule['late_qb_round']}. In round {rule['late_qb_round']} it takes the best quarterback left. "
        f"The other eleven teams follow ADP, with a little noise from how far that player usually slides. "
        f"I scored {rule['sims_per_slot']} drafts from every slot, every year from {rule['main_seasons'][0]} through {rule['main_seasons'][-1]}. "
        f"That is {main['n']} leagues. 2025 was held back. Same rule, no rewrite.",
        key="draft_setup",
    )

    section("The easy chart")
    claim("Do teams that take a quarterback early already score more?", key="draft_naive_claim")
    walk(
        f"If you only split the ADP teams, the ones who took their first quarterback in rounds 1 through 4 averaged {pts(naive['early'])} starter points. "
        f"The ones who waited until round 8 or later averaged {pts(naive['late'])}. "
        f"That is a {pts(naive_gap)} point gap toward taking a quarterback early, and the chart looks clean until you ask who those teams were. "
        f"A team that spent a third-round pick on a quarterback also lived with whoever was left at running back. "
        f"The late teams got a different board. I would not take a draft rule off that split.",
        key="draft_naive",
    )
    chart_heading("ADP teams, split by when they took a quarterback")
    st.plotly_chart(naive_figure(naive), width="stretch", config=CHART)
    st.caption(
        "Each bar is the average starter points for ADP teams in the simulated leagues, weeks 1 through 14. "
        "Early means the first quarterback came in rounds 1 through 4. Late means round 8 or later."
    )

    section("The rule")
    claim("The wait finished a few points ahead. That is not enough to call it a better plan.", key="draft_rule_claim")
    walk(
        f"Across {main['n']} leagues from {rule['main_seasons'][0]} through {rule['main_seasons'][-1]}, "
        f"the waiting team averaged {pts(main['strategy_points'])} starter points. "
        f"The other eleven averaged {pts(main['league_points'])}. "
        f"The gap is {signed(main['gap'])} points. "
        f"The ADP teams took their first quarterback in round {main['chalk_qb_round']:.1f} on average. "
        f"The waiting team took one in round {rule['late_qb_round']} every time, because that was the rule.",
        key="draft_gap",
    )
    walk(
        f"A t-test on the ten season averages asks whether that gap is above zero. "
        f"The mean season gap is {signed(main['t']['mean'])} points, with a spread of {pts(main['t']['sd'])}. "
        f"The t statistic is {main['t']['t']:.2f}, and the one-sided p-value is {p_text(main['t']['p'])}. "
        f"The 95 percent interval runs from {signed(main['t']['low'])} to {signed(main['t']['high'])}. "
        f"Zero sits inside that interval. A {signed(main['gap'])} point edge does not beat league average once the year-to-year swing is in the test. "
        f"I used the season as the unit. The 72 leagues inside one year all share that year's player outcomes, so they are not 720 separate seasons.",
        key="draft_ttest",
    )

    section("Year by year")
    claim(
        f"The wait won {years_up} of 10 seasons. {int(worst['season'])} is the year it lost the most.",
        key="draft_years_claim",
    )
    walk(
        f"{int(best['season'])} is the best year for the wait, {signed(best['gap'])} points, "
        f"and the waiting team made the top 6 in {pct(best['playoff_rate'])} of those leagues. "
        f"{int(worst['season'])} is the worst, {signed(worst['gap'])} points and a {pct(worst['playoff_rate'])} playoff rate. "
        f"The wait can win a year by 56 points and lose another by 30. "
        f"I would not draft off 2018 and ignore 2020.",
        key="draft_years",
    )
    chart_heading("Point gap by season")
    st.plotly_chart(season_figure(seasons, hold["seasons"]), width="stretch", config=CHART)
    st.caption(
        "Gold is a season the waiting team beat the other eleven. Red is a season it finished behind. "
        "The blue bar is 2025, scored after the rule was already frozen."
    )
    st.dataframe(season_table(pandas.concat([seasons, hold["seasons"]], ignore_index=True)), hide_index=True, width="stretch")

    section("Playoffs")
    claim("The waiting team made the top 6 in about half the leagues.", key="draft_playoff_claim")
    walk(
        f"In a 12-team league, half the teams make a 6-team playoff. "
        f"The waiting team made it in {main['chi_league']['made']} of {main['chi_league']['leagues']} leagues, {pct(main['playoff_rate'])}. "
        f"A chi-square test against 50 percent gives {main['chi_league']['chi']:.2f}, p = {p_text(main['chi_league']['p'])}. "
        f"That league count treats every simulated draft as its own league. "
        f"On the seasons themselves, the wait cleared 50 percent in {main['chi_season']['seasons_above']} of {main['chi_season']['seasons']} years. "
        f"That chi-square is {main['chi_season']['chi']:.2f}, p = {p_text(main['chi_season']['p'])}. "
        f"Neither cut says the wait made the playoffs more often than a team in that league should.",
        key="draft_chi",
    )
    chart_heading("Playoff rate for the waiting team")
    st.plotly_chart(playoff_figure(seasons), width="stretch", config=CHART)
    st.caption("The dotted line is 50 percent, six playoff spots in a 12-team league. Each bar is one season of simulated drafts.")

    section("Draft slot")
    claim("The wait was worst from the first pick.", key="draft_slot_claim")
    slot_gaps = main["leagues"].groupby("slot")["gap"].mean()
    worst_slot = int(slot_gaps.idxmin())
    best_slot = int(slot_gaps.idxmax())
    walk(
        f"Pick {worst_slot} is the hole, {signed(float(slot_gaps.loc[worst_slot]))} points against the other eleven. "
        f"Pick {best_slot} is the best slot for the wait, {signed(float(slot_gaps.loc[best_slot]))}. "
        f"From the first pick you spend the early rounds on backs and receivers, then you sit through a long wait until round 10. "
        f"The quarterbacks left at that turn are a different group than the ones a team at the other end of the snake sees. "
        f"The rule was written for every slot, so the test stays pooled. The slot chart is just where the wait hurt and where it helped.",
        key="draft_slot",
    )
    chart_heading("Point gap by draft slot")
    st.plotly_chart(slot_figure(main["leagues"]), width="stretch", config=CHART)
    st.caption("Average gap for the waiting team from each snake slot, 2015 through 2024. Gold is ahead of the other eleven.")

    section("2025")
    claim("The same rule had a better year in 2025. I am not rewriting the ten-year test off that.", key="draft_hold_claim")
    walk(
        f"2025 was held out. Same 12-team PPR league, same round {rule['late_qb_round']} wait, same {hold['n']} drafts. "
        f"The waiting team averaged {pts(hold['strategy_points'])} starter points, against {pts(hold['league_points'])} for the other eleven. "
        f"The gap is {signed(hold['gap'])}. The playoff rate is {pct(hold['playoff_rate'])}. "
        f"ADP teams took a quarterback even earlier that year, round {hold['chalk_qb_round']:.1f}. "
        f"A t-test needs more than one season, so 2025 is a check on the frozen rule. "
        f"The 2015 through 2024 numbers stay as they were.",
        key="draft_hold",
    )

    section("What this leaves out")
    walk(
        "The drafts have no waivers, no trades, and no manager changing his mind in week 3. "
        "The lineup is set from points already scored, and a player on bye sits. "
        "Average draft position comes from Fantasy Football Calculator mock drafts. "
        "Weekly points come from nflverse. "
        "A 10-team league, half PPR, or superflex would move quarterbacks, and the same wait could land in a different place. "
        "The rule on this page is the 12-team PPR wait until round 10. That is the only rule I scored.",
        key="draft_limit",
    )
    st.caption(
        "ADP: Fantasy Football Calculator, 12-team PPR mocks. Scoring: nflverse weekly player stats, PPR, weeks 1-14."
    )
