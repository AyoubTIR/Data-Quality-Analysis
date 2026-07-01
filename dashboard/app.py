import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    TABLE_LABELS,
    age_anomalies,
    completeness_score,
    coordinate_anomalies,
    duplicate_report,
    load_data,
    missing_report,
    nbv_anomalies,
    uniqueness_score,
    validity_score,
    vma_anomalies,
)

st.set_page_config(page_title="Data Quality Dashboard - Accidents 2024", layout="wide")

dfs = load_data()
df_caract, df_lieux, df_usagers, df_vehicules = (
    dfs["caract"],
    dfs["lieux"],
    dfs["usagers"],
    dfs["vehicules"],
)

st.title("Data Quality Dashboard")
st.caption("French road accident database - 2024 (data.gouv.fr)")

# ---------------------------------------------------------------- Top KPIs
overall_completeness = sum(
    completeness_score(missing_report(dfs[t], CATEGORICAL_COLUMNS[t])) for t in dfs
) / 4
overall_validity = validity_score(df_lieux, df_usagers, df_caract)
overall_uniqueness = sum(uniqueness_score(dfs[t]) for t in dfs) / 4
overall_score = round((overall_completeness + overall_validity + overall_uniqueness) / 3, 1)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Accidents (caract)", f"{len(df_caract):,}")
k2.metric("Lieux rows", f"{len(df_lieux):,}")
k3.metric("Users", f"{len(df_usagers):,}")
k4.metric("Vehicles", f"{len(df_vehicules):,}")
k5.metric("Overall quality score", f"{overall_score}/100")

st.divider()

tab_overview, tab_completeness, tab_validity, tab_duplicates, tab_score = st.tabs(
    ["Overview", "Completeness", "Validity & Anomalies", "Duplicates", "Quality Score"]
)

# ---------------------------------------------------------------- Overview
with tab_overview:
    table_choice = st.selectbox("Table", list(TABLE_LABELS.keys()), format_func=lambda k: TABLE_LABELS[k])
    df_sel = dfs[table_choice]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.write(f"**Shape**: {df_sel.shape[0]:,} rows x {df_sel.shape[1]} columns")
        st.write("**Column types**")
        st.dataframe(df_sel.dtypes.astype(str).rename("dtype"), width="stretch")
    with c2:
        st.write("**Preview**")
        st.dataframe(df_sel.head(20), width="stretch")

    st.write("**Number of accidents per month (2024)**")
    monthly = df_caract.groupby("mois").size().reset_index(name="accidents")
    fig = px.bar(monthly, x="mois", y="accidents")
    fig.update_xaxes(dtick=1, title="Month")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Completeness
with tab_completeness:
    st.write(
        "The standard missing rate (`NaN`) often underestimates the real missing rate, "
        "because this dataset hides missing values behind a `-1` code in categorical columns. "
        "The chart below distinguishes between the two."
    )
    for name in dfs:
        rep = missing_report(dfs[name], CATEGORICAL_COLUMNS[name])
        rep_nonzero = rep[rep["total_missing_pct"] > 0]
        st.subheader(TABLE_LABELS[name])
        if rep_nonzero.empty:
            st.success("No missing values detected (NaN or -1 code).")
            continue
        melted = rep_nonzero.melt(
            id_vars="column",
            value_vars=["missing_nan_pct", "hidden_-1_pct"],
            var_name="type",
            value_name="pct",
        )
        fig = px.bar(
            melted,
            x="column",
            y="pct",
            color="type",
            barmode="stack",
            labels={"pct": "% missing", "column": "Column"},
            color_discrete_map={"missing_nan_pct": "#4C78A8", "hidden_-1_pct": "#E45756"},
        )
        st.plotly_chart(fig, width="stretch")
        with st.expander("Column detail"):
            st.dataframe(rep, width="stretch")

# ---------------------------------------------------------------- Validity & anomalies
with tab_validity:
    st.subheader("Speed limits (`vma`, lieux table)")
    vma = vma_anomalies(df_lieux)
    n_invalid_vma = int(vma["is_invalid_vma"].sum())
    c1, c2 = st.columns([1, 3])
    c1.metric("Invalid values (> 130 km/h)", n_invalid_vma)
    vc = vma["vma"].value_counts().reset_index()
    vc.columns = ["vma", "count"]
    vc["status"] = vc["vma"].apply(lambda v: "invalid" if (v != -1 and (v <= 0 or v > 130)) else "valid")
    fig = px.bar(vc.sort_values("vma"), x="vma", y="count", color="status",
                 color_discrete_map={"valid": "#54A24B", "invalid": "#E45756"})
    c2.plotly_chart(fig, width="stretch")

    st.subheader("Number of lanes (`nbv`, lieux table)")
    nbv = nbv_anomalies(df_lieux)
    nbv_counts = nbv.value_counts().reset_index()
    nbv_counts.columns = ["nbv", "count"]
    nbv_counts["status"] = nbv_counts["nbv"].apply(
        lambda v: "missing (-1)" if v.strip() == "-1" else ("invalid" if v == "#VALEURMULTI" else "valid")
    )
    fig = px.bar(nbv_counts, x="nbv", y="count", color="status",
                 color_discrete_map={"valid": "#54A24B", "invalid": "#E45756", "missing (-1)": "#F58518"})
    st.plotly_chart(fig, width="stretch")

    st.subheader("User age (derived from `an_nais`)")
    age = age_anomalies(df_usagers)
    c1, c2, c3 = st.columns(3)
    c1.metric("Negative age", int(age["is_negative"].sum()))
    c2.metric("Age > 110 years", int(age["is_over_110"].sum()))
    c3.metric("Missing an_nais", int(age["an_nais"].isna().sum()))
    fig = px.histogram(age.dropna(subset=["age"]), x="age", nbins=100)
    st.plotly_chart(fig, width="stretch")

    st.subheader("GPS coordinates (caract table)")
    coord = coordinate_anomalies(df_caract)
    c1, c2 = st.columns(2)
    c1.metric("Coordinates at (0,0)", int(coord["is_null_island"].sum()))
    c2.metric("Out of world bounds", int(coord["is_out_of_bounds"].sum()))
    sample = coord[["lat_f", "long_f"]].rename(columns={"lat_f": "lat", "long_f": "lon"}).dropna()
    if len(sample) > 5000:
        sample = sample.sample(5000, random_state=0)
    st.map(sample, size=3)

    st.subheader("Format anomaly")
    st.info(
        "The `actp` column (users) encodes its missing value as `' -1'` (a text string with a leading space) "
        "instead of a clean numeric `-1` like the rest of the dataset."
    )

# ---------------------------------------------------------------- Duplicates
with tab_duplicates:
    keys = {"caract": "Num_Acc", "lieux": "Num_Acc", "usagers": "id_usager", "vehicules": "id_vehicule"}
    cols = st.columns(4)
    for col, name in zip(cols, dfs):
        rep = duplicate_report(dfs[name], keys[name])
        with col:
            st.metric(TABLE_LABELS[name], f"{rep['exact_duplicate_rows']} exact duplicates",
                      f"{rep['exact_duplicate_pct']}%")

    st.subheader("Num_Acc cardinality in the lieux table")
    st.write(
        "The `lieux` table should have exactly one row per accident. "
        "This is not the case for accidents that happened at a crossroad with several streets."
    )
    rep_lieux = duplicate_report(df_lieux, "Num_Acc")
    card = rep_lieux["key_cardinality"].reset_index(name="nb_accidents")
    card = card.rename(columns={"rows_per_key": "rows_per_accident"})
    fig = px.bar(card, x="rows_per_accident", y="nb_accidents", text="nb_accidents")
    st.plotly_chart(fig, width="stretch")
    st.warning(
        f"{rep_lieux['duplicate_key_rows']:,} accidents have more than one row in `lieux`. "
        "A direct caract <-> lieux join on Num_Acc would duplicate these accidents."
    )

# ---------------------------------------------------------------- Quality score
with tab_score:
    st.write("Composite score per dimension (0 to 100), computed per table.")
    rows = []
    for name in dfs:
        comp = completeness_score(missing_report(dfs[name], CATEGORICAL_COLUMNS[name]))
        uniq = uniqueness_score(dfs[name])
        rows.append({"table": TABLE_LABELS[name], "Completeness": comp, "Uniqueness": uniq})
    score_df = pd.DataFrame(rows)
    score_df["Validity"] = round(overall_validity, 1)

    melted = score_df.melt(id_vars="table", var_name="dimension", value_name="score")
    fig = px.bar(melted, x="table", y="score", color="dimension", barmode="group", range_y=[0, 100])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(score_df.set_index("table"), width="stretch")

    st.metric("Overall dataset quality score", f"{overall_score} / 100")
