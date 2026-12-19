# Binomial Option Pricer

Pricer de opciones por modelo binomial multiperíodo, calibrado a Black-Scholes, con app interactiva en Streamlit. Está armado a partir de los módulos de *Financial Engineering and Risk Management* (Columbia, Haugh e Iyengar) y se valida contra los ejemplos numéricos de esas clases.

## Qué hace

- **Opciones europeas y americanas** (call y put) por inducción hacia atrás, con detección de los nodos donde conviene ejercer antes.
- **Estrategia replicante autofinanciada** en cada nodo (acciones `x` y unidades de la cuenta de efectivo `y`). El costo inicial de la cartera coincide con el precio de la opción.
- **Dividendos proporcionales** con la condición de no arbitraje `d + c < R < u + c`.
- **Calibración a Black-Scholes**: `u = exp(σ√(T/n))`, `d = 1/u`, `R = exp(rT/n)`. Con `n → ∞` el precio converge al de Black-Scholes.
- **Opciones sobre futuros** (`Fₙ = Sₙ`, `Fₜ = E^Q[Fₜ₊₁]`).
- **Black-Scholes** con dividend yield, paridad put-call y **volatilidad implícita** por bisección (rechaza precios fuera del rango de no arbitraje).

## Validación contra el curso

| Caso | Parámetros | Curso | Este código |
|---|---|---|---|
| Call de 1 período | S0=100, u=1.07, R=1.01, K=102 | 2.76 | 2.7571 |
| Call europeo, 3 períodos | S0=100, u=1.07, R=1.01, K=100 | 6.57 | 6.5744 |
| Put americano, 3 períodos | S0=100, u=1.07, R=1.01, K=100 | 3.82 | 3.8239 |
| Put europeo sobre futuro | S0=100, r=2%, c=1%, σ=20%, T=0.5, n=10, K=100 | 5.21 | 5.2124 |

Además, los tests verifican que la estrategia replicante coincida con las diapositivas (`[0.598, -53.25]` en t=0), que sea autofinanciada, la paridad put-call, la convergencia a Black-Scholes y el rechazo de parámetros con arbitraje.

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 13 tests
streamlit run app.py      # app interactiva
```

Uso desde Python:

```python
from binomial_pricer import BinomialModel, price_option, bs_call

m = BinomialModel.from_black_scholes(S0=100, r=0.02, sigma=0.20, T=0.5, n=500, div_yield=0.01)
price_option(m, K=100, kind="call", style="american")["price"]
```

## Estructura

```
binomial_pricer/
  model.py          # modelo binomial, opciones, replicación, futuros
  blackscholes.py   # Black-Scholes y volatilidad implícita
app.py              # interfaz Streamlit (5 pestañas)
tests/test_pricer.py
```

## Limitaciones

- Dividendos proporcionales en cada período, no discretos (el curso también lo simplifica así).
- Tasa libre de riesgo y volatilidad constantes.
- La volatilidad implícita está pensada para opciones europeas.
- Para opciones europeas con el mismo vencimiento que el futuro, el precio sobre el futuro coincide con el de la opción sobre el spot, porque `Fₙ = Sₙ`.
