"""Explore historical Karachi asking prices using saved, evaluated models."""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import AREA_UNIT_TO_SQYD, load_artifacts, predict_property, format_pkr

st.set_page_config(page_title="Karachi House Price Estimator", page_icon="🏡", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer { max-width: 1160px; padding-top: 4rem; padding-bottom: 2rem; }
.hero { border-bottom: 2px solid #252c32; padding: 0 0 1.4rem; margin-bottom: .6rem; }
.hero .eyebrow { color: #68717b; font-size: .8rem; margin-bottom: .4rem; }
.hero h1 { color: #252c32; font-family: Georgia, serif; font-weight: 400; font-size: clamp(2rem, 4vw, 2.8rem); padding: .2rem 0; }
.hero p { color: #68717b; margin: .4rem 0 0; font-size: .95rem; }
[data-testid="stForm"] { border: 1px solid #d7dce0; border-radius: 4px; padding: 1.3rem; background: #fff; }
[data-testid="stMetric"] { border-top: 1px solid #d7dce0; padding: 1rem 0; }
[data-testid="stMetricValue"] { font-size: 1.5rem; white-space: normal; overflow-wrap: anywhere; }
h2, h3 { letter-spacing: -.02em; }
.result-card { border-top: 2px solid #a9b1b9; padding: 1.1rem 0; min-height: 175px; margin-bottom: .3rem; }
.result-card.primary { border-color: #315a78; }
.result-card .label { font-size: .85rem; color: #68717b; margin-bottom: .7rem; }
.result-card .price { color: #252c32; font-size: clamp(1.35rem, 2.4vw, 1.85rem); font-weight: 600; line-height: 1.35; overflow-wrap: anywhere; }
.result-card.primary .price { color: #315a78; }
.result-card .detail { font-size: .8rem; margin-top: .7rem; color: #68717b; }
@media (max-width: 640px) { .stMainBlockContainer { padding-top: 4.5rem; } .result-card { min-height: auto; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_artifacts(typed: bool = False) -> tuple[Any, dict, dict, dict]:
    """Load trusted project artifacts once per process."""
    return load_artifacts(PROJECT_ROOT / "models" / "typed" if typed else None)


def build_locality_frame(stats: dict) -> pd.DataFrame:
    """Build a stable table even when no locality records are available."""
    columns = ["Locality", "Listings", "Median asking price (PKR)", "Median price / sq yd (PKR)"]
    rows = [{columns[0]: name, columns[1]: int(info.get("count", 0)),
             columns[2]: float(info.get("median_price_pkr", 0)),
             columns[3]: float(info.get("median_price_per_sqyd", 0))}
            for name, info in stats.items() if not name.startswith("_")]
    return pd.DataFrame(rows, columns=columns).sort_values(columns[2], ascending=False)


def result_card(label: str, value: str, detail: str, primary: bool = False) -> None:
    """Render escaped result text, with wrapping for narrow screens."""
    style = "result-card primary" if primary else "result-card"
    st.markdown(f'<div class="{style}"><div class="label">{escape(label)}</div>'
                f'<div class="price">{escape(value)}</div><div class="detail">{escape(detail)}</div></div>',
                unsafe_allow_html=True)


def main() -> None:
    """Render the estimate, market explorer and model documentation."""
    try:
        typed = st.session_state.get("estimate_mode", "General residential (72 localities)") == "House / Apartment (9 localities)"
        artifacts = get_artifacts(typed)
        _, _, stats, meta = artifacts
        localities = sorted(name for name in stats if not name.startswith("_"))
        if not localities:
            raise ValueError("No locality records are available.")
        interval = meta["interval_coverage"]
        metrics = meta["metrics"]
    except (OSError, ValueError, KeyError, ImportError, EOFError) as error:
        st.error(f"Model artifacts could not be loaded: {error}")
        st.info("Install requirements-deploy.txt, then run python src/train.py if model files are missing.")
        st.stop()

    frame = build_locality_frame(stats)
    st.markdown(f'''<header class="hero">
    <div class="eyebrow">Karachi residential property / {meta['dataset_year']} data</div>
    <h1>Property price estimate</h1>
    <p>Compare an asking price with historical listings in the same locality.</p></header>''', unsafe_allow_html=True)
    st.radio("Estimate type", ["General residential (72 localities)", "House / Apartment (9 localities)"],
             horizontal=True, key="estimate_mode", help="General estimates combine residential types. Choose House / Apartment for type-specific predictions where available.")
    property_type = None
    if typed:
        property_type = st.radio("Property type", ["House", "Apartment"], horizontal=True, key="property_type")
        stats = meta["property_type_stats"][property_type]
    localities = sorted(name for name in stats if not name.startswith("_"))
    frame = build_locality_frame(stats)
    artifacts = (artifacts[0], artifacts[1], stats, meta)
    estimate_tab, market_tab, model_tab = st.tabs(["Estimate", "Market Explorer", "About the Model"])

    with estimate_tab:
        st.subheader("Property details")
        with st.form("estimate_form"):
            c1, c2, c3 = st.columns([1.5, 1, 1])
            default = localities.index("Clifton") if "Clifton" in localities else 0
            locality = c1.selectbox("Locality", localities, index=default, help="Localities covered by the selected property type.")
            area = c2.number_input("Area", min_value=0.01, max_value=20000.0, value=250.0, step=1.0)
            unit = c3.selectbox("Area unit", list(AREA_UNIT_TO_SQYD), help="1 sq yd = 9 sq ft. 1 marla = 30.25 sq yd. 1 kanal = 605 sq yd.")
            c1, c2 = st.columns(2)
            beds = c1.number_input("Bedrooms", min_value=1, max_value=20, value=3)
            baths = c2.number_input("Bathrooms", min_value=1, max_value=20, value=3)
            st.caption(f"Training sizes: {meta['input_bounds']['area_sqyd_min']:,.0f} to {meta['input_bounds']['area_sqyd_max']:,.0f} sq yd. Values outside this range receive a warning.")
            submitted = st.form_submit_button("Calculate estimate", type="primary", use_container_width=True)
        if submitted:
            # A failed request must not leave an earlier successful result on screen.
            st.session_state.pop("last_prediction", None)
            try:
                with st.spinner("Calculating your estimate…"):
                    st.session_state["last_prediction"] = predict_property(locality, area, unit, beds, baths, artifacts, property_type=property_type)
            except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                st.error(f"This estimate could not be calculated: {error}")
        result = st.session_state.get("last_prediction")
        if result and result.get("property_type") != property_type:
            result = None
            st.session_state.pop("last_prediction", None)
        if not result:
            st.info("Enter the property details above to calculate an estimate.")
        else:
            st.subheader("Estimated value")
            st.caption(f"Last calculated: {result.get('property_type') or 'General residential'} / {result['locality']} · {result['area_sqyd']:,.2f} sq yd · "
                       f"{result['bedrooms']} bedrooms · {result['bathrooms']} bathrooms. Submit again after changing the form.")
            c1, c2, c3 = st.columns(3)
            with c1:
                result_card("Estimated asking price", result["estimated_formatted"], f"PKR {result['estimated_pkr']:,.0f}", True)
            with c2:
                result_card("Likely price range", f"{result['low_formatted']} – {result['high_formatted']}",
                            f"{interval['target_coverage']:.0%} target coverage across similar listings")
            with c3:
                result_card("Locality median", result["locality_median_formatted"],
                            f"{result['locality_count']:,} training listings · {result['benchmark_locality']}")
            for warning in result["warnings"]:
                st.warning(warning)
            c1, c2 = st.columns([1.6, 1])
            with c1:
                chart = go.Figure(go.Bar(x=[result["estimated_pkr"], result["locality_median_pkr"]],
                    y=["Your estimate", "Locality median"], orientation="h", marker_color=["#315a78", "#a6afb7"],
                    text=[result["estimated_formatted"], result["locality_median_formatted"]], textposition="auto",
                    hovertemplate="%{y}<br>PKR %{x:,.0f}<extra></extra>"))
                chart.update_layout(height=260, title="Estimate and locality median", xaxis_title="Asking price (PKR)",
                                    margin=dict(l=0, r=15, t=55, b=30), yaxis=dict(autorange="reversed"))
                st.plotly_chart(chart, width="stretch")
            with c2:
                st.markdown("#### Locality comparison")
                st.write(f"Median locality price per sq yd: **{format_pkr(result['locality_median_ppsqyd'])}**.")
                st.caption("The locality median includes different property sizes and room counts; it is a broad benchmark.")
                st.caption(f"Range calibrated with out-of-fold training predictions; measured coverage on the held-out test set: "
                           f"{interval['oof_calibrated_test_coverage']:.2%}. Coverage is not a guarantee for one property.")
                st.download_button("Download estimate", json.dumps(result, indent=2), "karachi-estimate.json", "application/json")
        if typed:
            st.caption("House and Apartment use labelled listings. Area is the advertised size; the source does not consistently distinguish plot area from covered area.")
        else:
            st.caption("General residential estimates combine houses, apartments and portions. The source does not label individual property types.")

    with market_tab:
        st.subheader("Locality prices")
        st.write("Compare historical locality medians from the training split. These are asking prices from 2023.")
        c1, c2, c3 = st.columns([1.2, 1, 1])
        query = c1.text_input("Search locality", placeholder="Try DHA, Clifton or Bahria Town")
        min_listings = c2.slider("Minimum training listings", 1, 50, 5)
        ranking = c3.selectbox("Rank by", ["Median asking price (PKR)", "Median price / sq yd (PKR)", "Listings"])
        filtered = frame[(frame["Listings"] >= min_listings) & frame["Locality"].str.contains(query.strip(), case=False, regex=False)]
        filtered = filtered.sort_values(ranking, ascending=False)
        if filtered.empty:
            st.info("No localities match. Try a shorter search or a lower listing threshold.")
        else:
            st.caption(f"{len(filtered)} matching locality categories · showing the top {min(15, len(filtered))} in the chart")
            chart = px.bar(filtered.head(15).sort_values(ranking), x=ranking, y="Locality", orientation="h",
                           hover_data={"Listings": True}, color_discrete_sequence=["#315a78"])
            chart.update_layout(height=max(280, min(15, len(filtered)) * 32 + 100), yaxis_title=None,
                                margin=dict(l=0, r=20, t=20, b=30))
            st.plotly_chart(chart, width="stretch")
            st.dataframe(filtered, hide_index=True, width="stretch", column_config={
                "Listings": st.column_config.NumberColumn(format="%d"),
                "Median asking price (PKR)": st.column_config.NumberColumn(format="localized"),
                "Median price / sq yd (PKR)": st.column_config.NumberColumn(format="localized"),
            })
            st.download_button("Download filtered data", filtered.to_csv(index=False), "karachi-locality-benchmarks.csv", "text/csv")
        st.caption("Small groups provide less stable comparisons.")

    with model_tab:
        st.subheader("Model and data")
        st.write(f"**{meta['selected_model']}** · Selected by lowest five-fold cross-validation MAE on the training split.")
        cols = st.columns(3)
        cols[0].metric("Test mean absolute error", format_pkr(metrics["test_mae_pkr"]))
        cols[1].metric("Test R²", f"{metrics['test_r2']:.3f}")
        cols[2].metric("Measured range coverage", f"{interval['oof_calibrated_test_coverage']:.1%}")
        st.write(f"The cleaned dataset contains **{meta['train_rows'] + meta['test_rows']:,} listings**: "
                 f"**{meta['train_rows']:,}** for training and **{meta['test_rows']:,}** held out for evaluation.")
        with st.expander("How the estimate and range work", expanded=True):
            st.write(("Inputs include property type, " if typed else "Inputs include ") + "locality, area in square yards, bedrooms and bathrooms. Encoders, imputers and feature transforms "
                     "are fitted inside the model pipeline. Price-derived columns are excluded from the inputs.")
            st.write("Separate quantile models generate the range. Out-of-fold training predictions calibrate it; "
                     "the held-out test set measures coverage. The point estimate and range are fitted independently.")
        with st.expander("Data and limitations", expanded=True):
            st.write(f"Source: {meta['dataset_source']} ({meta['dataset_year']}).")
            st.write("These are historical asking prices. Property condition and exact coordinates are unavailable. "
                     "Rare localities, unusual sizes and luxury properties can have larger errors. R² is a model fit statistic, not percentage accuracy.")
            source_url = ("https://www.kaggle.com/datasets/faiqali1/karachi-pakistan-property-prices-2023" if typed
                          else "https://www.kaggle.com/datasets/swahajraza/karachi-house-prices-dataset-2023")
            st.caption(f"[Dataset source]({source_url})")
    st.divider()
    st.caption("Karachi House Price Estimator | University AI project")


if __name__ == "__main__":
    main()
