# CIKM 2026 Applied Research Track: Sharpe Ratio Optimization & System Design Playbook

---

## 1. Objective and Core Philosophy

The primary objective of this phase is to transition the PatchTST and TFT models from standard error-minimization (MSE) to a **Financial Engineering Framework**.

Standard models predict price, but a financial system must optimize risk-adjusted returns. We achieve this by predicting the Sharpe Ratio directly for future horizons ($H=3, 10, 50, 100, 200$) and using a custom, differentiable loss function that incorporates both Monte Carlo uncertainty (Goal 4) and a Regime Kill Switch (Goal 5).

---

## 2. Data Scaling & Partitioning (Global to Local)

Transformer architectures like PatchTST are data-hungry. Relying purely on 50 stocks will not unlock the full potential of the Channel-Independent (CI) architecture or the FNSPID dataset.

### 2.1 Global Pre-Training Pool

- **Asset Universe:** Expand from 50 stocks to a representative pool of 300–400 stocks  
- **Sector Balancing:** Select approximately 30 stocks from each of the 10–11 GICS sectors to ensure the model learns diverse, market-wide behaviors (e.g., tech vs. utilities during market stress)  
- **Temporal Split:** Use a chronological **90% Training / 10% Validation** split for tuning hyperparameters  
- **Lookback Window:** Fixed **252-day** (one trading year) lookback window  
- **Objective:** Train the shared PatchTST/TFT encoder using standard MSE loss to learn the fundamental "language" of price and volume movements  

### 2.2 Local Fine-Tuning Portfolios

- **Asset Universe:** Specific 5, 25, and 50 stock groups  
- **Temporal Split:** **60% Training / 20% Validation / 20% Test** chronological split  

---

## 3. Network Architecture (Multi-Task Heads)

Instead of predicting a single scalar value, the model must simultaneously comprehend expected returns, risk, and the resulting ratio.

### 3.1 The Shared Backbone

- Retain globally pre-trained encoder weights  
- Freeze backbone or use very low learning rate (e.g., 1e-6) during fine-tuning  

### 3.2 The Three MLP Heads

1. **Return Head:** Predicts expected portfolio return ($E[R_p]$)  
2. **Volatility Head:** Predicts expected risk ($\sigma_p$)  
3. **Sharpe Head:** Predicts risk-adjusted return  

---

## 4. The Mathematical Framework: Custom Loss Formulation

We replace `nn.MSELoss()` with a joint Multi-Task Loss.

> **Important:** Use `torch.mean()` and `torch.var()` to keep computations differentiable.

### 4.1 Enhanced Sharpe Loss

$$
L_{Sharpe} = -\frac{E[R_p - R_f]}{\sigma_{combined}} + \lambda \, \text{MSE}(\hat{S}, S)
$$

- Minimizing this maximizes Sharpe ratio  
- $\sigma_{combined}$ incorporates Monte Carlo uncertainty  
- High uncertainty → higher penalty  
- $\lambda$ balances ratio optimization vs fitting historical Sharpe  

### 4.2 Total Multi-Task Loss

$$
L_{total} = \alpha L_{Sharpe} + \beta L_{Return} + \gamma L_{Volatility} + \text{Penalty}_{KillSwitch}
$$

- $\alpha, \beta, \gamma$ are **learnable parameters (`nn.Parameter`)**  
- Allows dynamic prioritization of return vs risk  

#### Kill Switch Penalty

- Trigger: `Predicted_Volatility > Rolling_Z_Score_Threshold`  
- Adds large penalty to loss  
- Encourages safe allocations during volatile regimes  

---

## 5. CIKM Evaluation & Narrative Strategy

The evaluation must demonstrate **capital preservation superiority**.

### 5.1 Strategic Model Partitioning (Risk Floor)

1. **Standard Baselines:**  
   Train GRU, RNN, LSTM, CNN, Transformers, TimesNet, PatchTST, TFT using MSE  

2. **Optimized System:**  
   Apply custom loss + Kill Switch only to PatchTST and TFT  

---

### 5.2 Evaluation Metrics

- **Primary:**  
  - Sharpe Ratio  
  - Max Drawdown (MDD)  

- **Secondary:**  
  - Directional accuracy of Sharpe changes  
  - MSE / MAE  

---

### 5.3 Simulated Trading Backtest

- Go **Long** top 10% predicted Sharpe stocks  
- Go **Short** bottom 10%  
- Compare vs **S&P 500 Buy-and-Hold**  

---

### 5.4 Visual Evidence

#### Ablation Table

Compare:
- TimesNet (MSE)  
- PatchTST (MSE)  
- PatchTST (Optimized)  

Show:
- Higher Sharpe  
- Lower MDD  

#### Regime Analysis Plot

- Portfolio value over time  
- Highlight regions where Kill Switch activates  
- Demonstrates crash protection capability  

---