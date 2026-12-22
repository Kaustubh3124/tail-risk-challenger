"""streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tailrisk import backtest as bt, charts, cli, evaluate  # noqa: E402

st.set_page_config(page_title="Tail-risk challenger", layout="wide")


@st.cache_resource
def results():
    return cli.load_results()


ev, rob, shap = results()
rows, hold = ev["scored"], ev["holdout"]
st.title("Can machine learning measure tail risk better?")
st.caption("VaR and Expected Shortfall for eight Indian equity books. Champion: GJR-FHS. Challenger: GBM+CP. "
           "Hold-out: January 2022 to October 2026.")
t1, t2, t3, t4 = st.tabs(["Decision", "Try to break it", "Explore a book", "What the model learned"])

with t1:
    st.subheader("Passes the approval rule. Still not ready to replace the champion.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Approval rule, fixed before testing**")
        for k, v in ev["checks"].items():
            st.markdown(f"- {'✅' if v else '❌'} {k}")
    with b:
        st.markdown("**What validation found afterwards**")
        st.markdown(f"- {rob['share_2022_23']:.0%} of the gain comes from 2022 and 2023\n"
                    f"- From 2024 there is none (t = {rob['t_2024_on']:.1f})\n"
                    f"- Against the plain champion: t = {ev['tests'][3]['t']:.1f}, not significant\n"
                    f"- It needs slightly more capital than the champion")
    s = hold["summary"]
    st.dataframe(pd.DataFrame({
        "FZ loss (lower is better)": s.fz.map("{:.3f}".format), "99% breach rate": s.rate99.map("{:.2%}".format),
        "Kupiec passes": s.kupiec_pass.map("{}/8".format), "ES passes": s.es_pass.map("{}/8".format),
        "Books ever red": s.red_books, "Average 99% VaR": s.avg_var99.map("{:.2%}".format),
        "Capital, % of book": s.capital.map("{:.1%}".format)}), width="stretch")
    st.pyplot(charts.breach_rates(ev["ci99"], s))

with t2:
    st.markdown("Choose the opponent, the period and the books, and see whether the challenger's win survives.")
    c = st.columns(3)
    chal = c[0].selectbox("Challenger", ["GBM+CP", "GBM", "NN+CP", "NN"])
    opp = c[1].selectbox("Opponent", ["GJR-FHS+CP", "GJR-FHS", "GARCH-t", "EWMA", "HS"])
    years = c[2].slider("Years", 2022, 2026, (2022, 2026))
    allb = sorted(rows.book.unique())
    pick = st.multiselect("Books", allb, default=allb) or allb
    drop = st.slider("Remove the challenger's best days", 0, 20, 0)
    x = hold["rows"]
    x = x[x.book.isin(pick) & x.next_date.dt.year.between(*years)]
    d = evaluate.daily(x)
    gap = (d[chal] - d[opp]).sort_values().iloc[drop:].sort_index()
    mean, t = bt.diebold_mariano(gap, 0 * gap)
    m = st.columns(3)
    m[0].metric("Diebold-Mariano t", f"{t:.2f}")
    m[1].metric("Verdict at 5%", "Challenger better" if t < -1.645 else "Opponent better" if t > 1.645 else "Cannot tell")
    m[2].metric("Trading days", f"{len(gap):,}")
    st.line_chart((-gap).cumsum().rename("Cumulative advantage of the challenger"))

with t3:
    c = st.columns([2, 3, 2])
    book = c[0].selectbox("Book", allb, index=allb.index("Large cap"))
    models = c[1].multiselect("Models (up to two)", evaluate.ORDER, default=["GJR-FHS", "GBM+CP"], max_selections=2) or ["GJR-FHS"]
    crore = c[2].number_input("Book size, INR crore", 1.0, 100000.0, 100.0)
    lo, hi = rows.next_date.min().date(), rows.next_date.max().date()
    span = st.slider("Period", lo, hi, (pd.Timestamp("2024-01-01").date(), hi))
    a, b = map(pd.Timestamp, span)
    colours = [charts.CHAMP, charts.CAND]
    st.pyplot(charts.var_path(rows, book, a, b, models=tuple(zip(models, colours))))
    x = rows[(rows.book == book) & (rows.next_date >= a) & (rows.next_date <= b) & rows.model.isin(models)]
    out = []
    for name, g in x.groupby("model"):
        last = g.sort_values("date").iloc[-1]
        out.append({"Model": name, "Days": len(g), "99% breaches": int(g.b99.sum()), "Expected": round(len(g) * 0.01, 1),
                    "Kupiec p": round(bt.kupiec(g.b99, 0.01), 3), "Latest 99% VaR, INR cr": round(last.var99 * crore, 2),
                    "Latest 97.5% ES, INR cr": round(last.es975 * crore, 2)})
    st.dataframe(pd.DataFrame(out).set_index("Model"), width="stretch")

with t4:
    st.pyplot(charts.drivers(shap))
    st.markdown("It raises risk after a week of market falls, and when market volatility is above its six-month level.")
