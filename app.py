"""Streamlit app: binomial option pricer calibrated to Black-Scholes."""

import numpy as np
import pandas as pd
import streamlit as st

from binomial_pricer import (
    BinomialModel,
    bs_price,
    implied_vol,
    price_option,
    price_option_on_futures,
    replicating_strategy,
)

st.set_page_config(page_title="Binomial Option Pricer", layout="wide")
st.title("Pricer binomial calibrado a Black-Scholes")
st.caption(
    "Opciones europeas y americanas, estrategia replicante, opciones sobre futuros "
    "y volatilidad implícita. Basado en el modelo binomial de Columbia FE&RM."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Parámetros")
    kind = st.radio("Tipo", ["call", "put"], horizontal=True, index=1)
    style = st.radio("Ejercicio", ["european", "american"], horizontal=True)
    S0 = st.number_input("Precio inicial S0", 1.0, 10_000.0, 100.0, 1.0)
    K = st.number_input("Strike K", 1.0, 10_000.0, 100.0, 1.0)
    T = st.number_input("Vencimiento T (años)", 0.05, 10.0, 0.5, 0.05)
    r = st.number_input("Tasa libre de riesgo r (continua)", 0.0, 1.0, 0.02, 0.005, format="%.3f")
    c = st.number_input("Dividend yield (continuo)", 0.0, 1.0, 0.01, 0.005, format="%.3f")
    sigma = st.number_input("Volatilidad σ", 0.01, 3.0, 0.20, 0.01, format="%.2f")
    n = st.slider("Períodos n", 1, 500, 50)

model = BinomialModel.from_black_scholes(S0, r, sigma, T, n, div_yield=c)
res = price_option(model, K, kind, style)
bs = bs_price(kind, S0, K, r, sigma, T, c)

tab_price, tab_conv, tab_rep, tab_fut, tab_iv = st.tabs(
    ["Precio", "Convergencia", "Replicación", "Futuros", "Vol. implícita"]
)

# ------------------------------------------------------------------ precio
with tab_price:
    a, b, d = st.columns(3)
    a.metric(f"Binomial ({style})", f"{res['price']:.4f}")
    b.metric("Black-Scholes (europea)", f"{bs:.4f}")
    if style == "european":
        d.metric("Diferencia vs BS", f"{res['price'] - bs:+.5f}")
    else:
        d.metric("Prima de ejercicio anticipado", f"{res['price'] - bs:+.5f}")
    st.write(
        f"Probabilidad neutral al riesgo **q = {model.q:.4f}**, u = {model.u:.5f}, "
        f"d = {model.d:.5f}, R = {model.R:.6f} por período. "
        "La probabilidad real de suba no entra en el precio."
    )
    if style == "american":
        nodes = int(sum(e.sum() for e in res["exercise"]))
        st.write(f"Nodos donde conviene ejercer antes de tiempo: **{nodes}**.")
        if kind == "call" and c == 0:
            st.info("Un call americano sobre una acción sin dividendos nunca se ejerce antes: vale lo mismo que el europeo.")

# ------------------------------------------------------------------ convergencia
with tab_conv:
    st.write("El precio binomial converge al de Black-Scholes cuando n crece.")
    ns = sorted(set(list(range(1, 60)) + list(range(60, 401, 10))))
    rows = []
    for k in ns:
        mk = BinomialModel.from_black_scholes(S0, r, sigma, T, k, div_yield=c)
        rows.append(price_option(mk, K, kind, "european")["price"])
    df = pd.DataFrame({"Binomial": rows, "Black-Scholes": bs}, index=pd.Index(ns, name="n"))
    st.line_chart(df)
    st.caption("Con n bajo se ve el zigzag típico del binomial (depende de dónde cae el strike respecto de la grilla).")

# ------------------------------------------------------------------ replicación
with tab_rep:
    st.write(
        "Estrategia autofinanciada que replica una opción **europea**: en cada nodo se tienen "
        "`x` acciones e `y` unidades de la cuenta de efectivo (valor = x·S + y·Rᵗ)."
    )
    n_rep = max(2, min(n, 12))
    if n_rep != n:
        st.caption(f"Para que la tabla sea legible se usa n = {n_rep} en esta pestaña.")
    mr = BinomialModel.from_black_scholes(S0, r, sigma, T, n_rep, div_yield=c)
    eu = price_option(mr, K, kind, "european")
    strat = replicating_strategy(mr, eu["lattice"])
    t_sel = st.slider("Período t", 0, n_rep - 1, 0)
    S_t = mr.stock_nodes(t_sel)
    tbl = pd.DataFrame(
        {
            "Subas (j)": np.arange(t_sel + 1),
            "Precio acción": S_t,
            "Valor opción": eu["lattice"][t_sel],
            "Acciones x": strat[t_sel][:, 0],
            "Efectivo y (unidades)": strat[t_sel][:, 1],
        }
    )
    tbl["Valor cartera x·S + y·Rᵗ"] = tbl["Acciones x"] * tbl["Precio acción"] + tbl[
        "Efectivo y (unidades)"
    ] * mr.R**t_sel
    st.dataframe(tbl.round(4), hide_index=True, width="stretch")
    x0, y0 = strat[0][0]
    st.success(
        f"Costo inicial de la cartera replicante = {x0 * S0 + y0:.4f}  |  "
        f"precio de la opción = {eu['price']:.4f}. Tienen que coincidir; si no, habría arbitraje."
    )

# ------------------------------------------------------------------ futuros
with tab_fut:
    st.write(
        "Opción sobre un contrato de futuros con el mismo vencimiento. "
        "Se arma la grilla del futuro con Fₙ = Sₙ y Fₜ = E^Q[Fₜ₊₁]."
    )
    fut = price_option_on_futures(model, K, kind, style)
    st.metric(f"{kind} {style} sobre futuro", f"{fut['price']:.4f}")
    st.caption(
        "Con S0=100, K=100, T=0.5, r=2%, dividend yield 1%, σ=20% y n=10, el put europeo da 5.21 "
        "(ejemplo de la clase)."
    )
    st.write(f"Precio del futuro hoy: F₀ = {fut['futures'][0][0]:.4f}  (spot = {S0:.2f}).")
    st.caption(
        "Si la opción es europea y vence junto con el futuro, el pago final es idéntico al de la opción "
        "sobre el spot (Fₙ = Sₙ), así que el precio coincide. La diferencia aparece en las americanas."
    )

# ------------------------------------------------------------------ vol implícita
with tab_iv:
    st.write("Dado un precio de mercado de una opción **europea**, se despeja σ de Black-Scholes.")
    mkt = st.number_input("Precio de mercado de la opción", 0.0001, 10_000.0, float(round(bs, 4)), 0.01)
    try:
        iv = implied_vol(mkt, kind, S0, K, r, T, c)
        st.metric("Volatilidad implícita", f"{iv:.2%}")
    except ValueError as e:
        st.error(str(e))
