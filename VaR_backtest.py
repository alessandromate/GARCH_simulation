import yfinance as yf
from arch import arch_model
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#Accessing and downloading the data
ticker = "PEP"
data = yf.download(ticker, start="2020-01-01", end="2025-12-31", auto_adjust=True)

if data.empty:
    raise ValueError("The download has failed")
if isinstance(data.columns, pd.MultiIndex):
    close_prices = data['Close'][ticker]
else:
    close_prices = data['Close']

#calculating daaily r_t
returns_series = 100 * close_prices.pct_change().dropna()
returns_np = returns_series.values.flatten()
dates = returns_series.index
#fitting the model using MLE
model = arch_model(returns_series, vol='Garch', p=1, q=1, rescale=False)
model_fit = model.fit(disp='off')
#extracting sigma_t and calculating the VaR (95%)
sigma_t = model_fit.conditional_volatility.values.flatten()
# mu= 0 and Z_0.95 confidence -1.645
forecasted_var = -1.645 * sigma_t
#reporting VaR Breaches with black dots when r_t > VaR)
is_breach = returns_np < forecasted_var
breach_dates = dates[is_breach]
breach_values = returns_np[is_breach]
tot_days = len(close_prices)
tot_breaches = len(breach_dates)
breaches_perc = tot_breaches / tot_days
#console output
print(f'breaches percentage : {breaches_perc * 100:.2f}%')
#plotting
plt.figure(figsize=(12, 7))
plt.plot(dates, returns_np, label='Daily Returns ($r_t$)', color='gray', alpha=0.4, lw=0.8)
plt.plot(dates, forecasted_var, label='Dynamic VaR 95% (GARCH)', color='red', lw=1.2)
plt.scatter(breach_dates, breach_values, color='black', marker='o', s=15, label='VaR Breaches')
plt.title(f"GARCH(1,1) Value-at-Risk Backtesting: {ticker}", fontsize=14)
plt.ylabel("Returns %")
plt.xlabel("Date")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()
