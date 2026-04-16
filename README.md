[README.md](https://github.com/user-attachments/files/26799052/README.md)
# European Options Pricer

A professional Python implementation of European options pricing, combining three complementary approaches: **Black-Scholes analytical formula**, **Monte Carlo simulation**, and **Cox-Ross-Rubinstein (CRR) binomial tree**. Includes Greeks computation, implied volatility calibration on real market data, and comprehensive visualizations.

Built as part of a quantitative finance project at **Arts et Métiers ParisTech**.

---

## Features

### Pricing Models
- **Black-Scholes** — closed-form analytical pricing for European calls and puts
- **Monte Carlo** — vectorized simulation with 95% confidence interval (convergence in $1/\sqrt{N}$)
- **CRR Binomial Tree** — discrete-time replicating portfolio approach, converging to Black-Scholes as $N \to \infty$

### Greeks (Sensitivity Analysis)
Full analytical computation of the five main Greeks: **Delta**, **Gamma**, **Vega**, **Theta**, **Rho**

### Implied Volatility Calibration
- **Newton-Raphson** method using Vega as derivative
- **Brent** method (guaranteed convergence, robust for deep ITM/OTM options)
- Real market data via `yfinance` (mid bid-ask pricing)

### Visualizations
- Monte Carlo convergence with confidence band
- Price sensitivity to σ, K, T
- Greeks profiles
- CRR convergence toward Black-Scholes
- Replicating portfolio (α, β, W) across the binomial tree
- Implied volatility smile/skew on real SPY options

---

## Project Structure

```
european-options-pricer/
├── option.py              # Option class — pricing, Greeks, implied vol
├── market_data.py         # Market data fetching via yfinance
├── visualizations.py      # All plotting functions
├── explore.ipynb          # Demo notebook
└── README.md
```

---

## Quick Start

### Installation

```bash
pip install numpy scipy matplotlib yfinance
```

### Basic Usage

```python
from option import Option

# Create a European call option
opt = Option(K=100, S0=100, T=1, sigma=0.2, r=0.05, type_option='call')

# Black-Scholes analytical price
print(opt.black_scholes())        # 10.45

# Monte Carlo price with 95% confidence interval
price, ci, _ = opt.monte_carlo(n_simulations=100_000)
print(price, ci)

# Greeks
print(opt.delta())   # 0.637
print(opt.gamma())   # 0.019
print(opt.vega())    # 37.5
print(opt.theta())   # -6.4
print(opt.rho())     # 53.2
```

### CRR Binomial Tree

```python
# Create option with N time steps
opt_crr = Option(K=100, S0=100, T=1, sigma=0.2, r=0.05, type_option='call', N=100)

# Price + replicating portfolio (alpha, beta)
price, alpha, beta = opt_crr.progDynCRR()
print(f"Price: {price:.4f}, Delta hedge: {alpha:.4f}, Bond position: {beta:.4f}")
```

### Implied Volatility on Real Market Data

```python
from market_data import get_option_data_call, get_market_data

# Fetch SPY options chain
calls, opt_date, S0 = get_option_data_call("SPY", idx_maturity=5)
K, S0, T, iv_market, C_mid, r, _ = get_market_data(calls, opt_date, S0, idx_orderbook=10)

# Calibrate implied vol
opt = Option(K=K, S0=S0, T=T, sigma=0.2, r=r, type_option='call')
iv = opt.implied_vol_brent(C_mid)
print(f"Implied vol: {iv:.4f} | Market (yfinance): {iv_market:.4f}")
```

---

## Results

### Monte Carlo Convergence toward Black-Scholes
Monte Carlo price converges to the analytical Black-Scholes price as the number of simulations increases. The 95% confidence interval shrinks at rate $1/\sqrt{N}$.

![Monte Carlo convergence](images/mc_convergence.png)

### CRR Convergence toward Black-Scholes
The CRR binomial tree price converges to Black-Scholes as the number of time steps $N \to \infty$.

![CRR convergence](images/crr_convergence.png)

### Greeks Profiles
Analytical sensitivities of the option price with respect to underlying price (Delta, Gamma), volatility (Vega), time (Theta), and interest rate (Rho).

![Greeks](images/greeks.png)

### Replicating Portfolio (CRR)
At each node of the binomial tree, the option is replicated by a portfolio of $\alpha$ shares and $\beta$ risk-free bonds. The dashed lines delimit the ITM/OTM frontier.

![Replicating portfolio](images/replicating_portfolio.png)

---

## Mathematical Background

### Black-Scholes Formula

$$C = S_0 \cdot N(d_1) - K e^{-rT} \cdot N(d_2)$$

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$

### Monte Carlo Pricing

Under the risk-neutral measure $\mathbb{Q}$:

$$C = e^{-rT} \cdot \mathbb{E}^{\mathbb{Q}}[\max(0, S(T) - K)]$$

$$S(T) = S_0 \cdot \exp\left((r - \tfrac{\sigma^2}{2})T + \sigma\sqrt{T} \cdot Z\right), \quad Z \sim \mathcal{N}(0,1)$$

### CRR Binomial Tree

$$u = e^{\sigma\sqrt{\Delta t}}, \quad d = \frac{1}{u}, \quad q = \frac{e^{r\Delta t} - d}{u - d}$$

Backward induction via replicating portfolio:

$$\alpha_t = \frac{W_{t+1}^u - W_{t+1}^d}{S_t(u - d)}, \quad \beta_t = \frac{1}{1+r_{\Delta t}} \cdot \frac{d \cdot W_{t+1}^u - u \cdot W_{t+1}^d}{d - u}$$

---

## Dependencies

| Library | Usage |
|---|---|
| `numpy` | Vectorized computation |
| `scipy` | Normal distribution, Brent root-finding |
| `matplotlib` | Visualizations |
| `yfinance` | Real options market data |

---

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy.
- Cox, J., Ross, S. & Rubinstein, M. (1979). *Option Pricing: A Simplified Approach*. Journal of Financial Economics.
- Hull, J. (2022). *Options, Futures, and Other Derivatives*. Pearson.

---

*Arts et Métiers ParisTech — Quantitative Finance Project*
