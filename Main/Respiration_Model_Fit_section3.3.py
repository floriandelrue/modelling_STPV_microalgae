# ============================================================
# Introduction
# ============================================================
# This code calibrates the Respiration on light Model for the three datasets: 
# Filter, No Filter, and all pooled data
# ============================================================





import matplotlib.pyplot as plt

import numpy as np

from scipy.stats import f as f_dist

from scipy import stats

import pandas as pd

import statsmodels.api as sm


# ============================================================
# Read Experimental Data from csv files
# ============================================================


dataF = np.loadtxt("data_sections3.2_3.3_F.csv", delimiter=";", dtype=float)
dataNF = np.loadtxt("data_sections3.2_3.3_NF.csv", delimiter=";", dtype=float)

# --- Coefficient Correlation Function ---

def r_squared(data, total):
    data_moy = np.average(data)
    residue = np.sum((data-total)**2)
    sum_squares = np.sum((data-data_moy)**2)
    return 1 - residue/sum_squares


# --- Function that estimates the biomass respiration on light ---
 
def Respi(params, D, A, B, C):
    prod, Temp, I = params
    return (A+ B*Temp + C*I)*prod + D 
 
p = 4   # number of parameters of the model


# ============================================================
# Spearman test to determine the correlation between the experimental values of
# the respiration to productivity ratio and the other parameters (biomass 
# productivity, light intensity and temperature)
# ============================================================


res = stats.spearmanr(dataF[:,0], dataF[:,3]/dataF[:,2])
res2 = stats.spearmanr(dataNF[:,0], dataNF[:,3]/dataNF[:,2])

res3 = stats.spearmanr(dataF[:,1], dataF[:,3]/dataF[:,2])
res4 = stats.spearmanr(dataNF[:,1], dataNF[:,3]/dataNF[:,2])


print("Spearman coefficient with the data at 45°C:")
print("R/P and Temperature:")
print("Filter: r_S = ", res.statistic, " ; p-value = ", res.pvalue)
print("No Filter: r_S = ", res2.statistic, " ; p-value = ", res2.pvalue)
print("R/P and Light:")
print("Filter: r_S = ", res3.statistic, " ; p-value = ", res3.pvalue)
print("No Filter: r_S = ", res4.statistic, " ; p-value = ", res4.pvalue)



#Exclude T = 45C as the measurements were not accurate

dataF = dataF[dataF[:,0] != 45]
dataNF = dataNF[dataNF[:,0] != 45]


res = stats.spearmanr(dataF[:,0], dataF[:,3]/dataF[:,2])
res2 = stats.spearmanr(dataNF[:,0], dataNF[:,3]/dataNF[:,2])

res3 = stats.spearmanr(dataF[:,1], dataF[:,3]/dataF[:,2])
res4 = stats.spearmanr(dataNF[:,1], dataNF[:,3]/dataNF[:,2])


print("Spearman coefficient without the data at 45°C:")
print("R/P and Temperature:")
print("Filter: r_S = ", res.statistic, " ; p-value = ", res.pvalue)
print("No Filter: r_S = ", res2.statistic, " ; p-value = ", res2.pvalue)
print("R/P and Light:")
print("Filter: r_S = ", res3.statistic, " ; p-value = ", res3.pvalue)
print("No Filter: r_S = ", res4.statistic, " ; p-value = ", res4.pvalue)


# ============================================================
# Fit using Ordinary Least Squares
# ============================================================

# ── No Filter ─────────────────────────────────────────────────────────


x_NF, y_NF = [dataNF[:,2], dataNF[:,0], dataNF[:,1]], dataNF[:,3]

X_NF = pd.DataFrame({
    'prod': dataNF[:,2],
    'Temp_prod': dataNF[:,0]*dataNF[:,2],
    'I_prod': dataNF[:,1]*dataNF[:,2],
})

X_NF = sm.add_constant(X_NF)
modelNF = sm.OLS(dataNF[:,3], X_NF).fit()
print("No Filter, params: ", modelNF.params)
print("No Filter, std: ", modelNF.bse)
D_NF, A_NF, B_NF, C_NF = modelNF.params[['const', 'prod', 'Temp_prod', 'I_prod']]

RSS_NF = np.sum((y_NF - Respi(x_NF, D_NF, A_NF, B_NF, C_NF)) ** 2)
R2_NF = r_squared(y_NF, Respi(x_NF, D_NF, A_NF, B_NF, C_NF))

print('R2 no filter', R2_NF)

# ── Filter ─────────────────────────────────────────────────────────


x_F,  y_F  = [dataF[:,2], dataF[:,0], dataF[:,1]], dataF[:,3]

X_F = pd.DataFrame({
    'prod': dataF[:,2],
    'Temp_prod': dataF[:,0]*dataF[:,2],
    'I_prod': dataF[:,1]*dataF[:,2],
})

X_F = sm.add_constant(X_F)
modelF = sm.OLS(dataF[:,3], X_F).fit()

D_F, A_F, B_F, C_F = modelF.params[['const', 'prod', 'Temp_prod', 'I_prod']]

RSS_F  = np.sum((y_F  - Respi(x_F, D_F, A_F, B_F, C_F))  ** 2)
R2_F = r_squared(y_F, Respi(x_F, D_F, A_F, B_F, C_F))

# ── Pooled data ─────────────────────────────────────────────────────────

X_pool = pd.concat([X_F, X_NF], axis=0, ignore_index=True)
x_pool = np.hstack((x_F, x_NF))
y_pool = np.concat([y_F, y_NF])
model_pool = sm.OLS(y_pool, X_pool).fit()
D_pool, A_pool, B_pool, C_pool = model_pool.params[['const', 'prod', 'Temp_prod', 'I_prod']]

print("Pooled data, params: ", model_pool.params)
print("Pooled data, std: ", model_pool.bse)


RSS_pool = np.sum((y_pool - Respi(x_pool, D_pool, A_pool, B_pool, C_pool)) ** 2)
R2_pool = r_squared(y_pool, Respi(x_pool, D_pool, A_pool, B_pool, C_pool))
print('R2 pool', R2_pool)

# ============================================================
# F-test to test if the two models are different (No Filter vs Filter)
# ============================================================



RSS_sep = RSS_F + RSS_NF

df_sep = (len(y_F) + len(y_NF)) - 2 * p   # degrees of freedom, unconstrained

std_pool = model_pool.bse

df_pool = len(y_pool) - p                  # degrees of freedom, constrained

df_num = df_pool - df_sep                  # extra constraints = p
df_den = df_sep

F_stat = ((RSS_pool - RSS_sep) / df_num) / (RSS_sep / df_den)
p_value = 1 - f_dist.cdf(F_stat, df_num, df_den)

# ============================================================
# Print the results
# ============================================================

print("=== Separate fits ===")

print(f"  Unfiltered params: {np.round(modelNF.params, 7)}")
print(f" Std UnFiltered params: {np.round(modelNF.bse,  7)}")
print(f"  Filtered params: {np.round(modelF.params,  7)}")
print(f" Std Filtered params: {np.round(modelF.bse,  7)}")

print(f"  R2, unfiltered = {R2_NF:.4f}")

print(f"  R2, filtered = {R2_F:.4f}")

print("\n=== Pooled fit ===")
print(f"  Shared params: {np.round(model_pool.params, 7)}")
print(f" Std Shared params: {np.round(std_pool,  7)}")

print(f"  R2, pooled = {R2_pool:.4f}")

print("\n=== F-test ===")
print(f"  F({df_num}, {df_den}) = {F_stat:.4f}")
print(f"  p-value = {p_value:.4f}")
alpha = 0.05
if p_value < alpha:
    print(f"  → Systems are SIGNIFICANTLY DIFFERENT (p < {alpha})")
else:
    print(f"  → No significant difference detected (p ≥ {alpha})")


# ============================================================
# Plots
# ============================================================



def plot_parity_ols(text1, text2, graph_color, Y, X_design, model, confidence=0.95,
                     label=None, xlabel='Measured', ylabel='Predicted', title=None):

    Y_pred = np.asarray(model.predict(X_design))

    # Residual-based uncertainty (same method as for the other models)
    residuals = Y_pred - Y
    std_pred = np.sqrt(np.var(residuals)) * np.ones_like(Y_pred)

    r2 = r_squared(Y, Y_pred)

    fig, ax = plt.subplots(figsize=(6, 6))

    lims = [min(Y.min(), Y_pred.min()), max(Y.max(), Y_pred.max())]
    margin = 0.1 * (lims[1] - lims[0])
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect parity')

    ax.errorbar(Y, Y_pred, yerr=std_pred,
                fmt='o', color=graph_color, ecolor='gray', ms=8,
                elinewidth=1, capsize=3, label=label or 'Data points')

    diff = lims[1] - lims[0]
    ax.text(0.1 * diff + lims[0], 0.9 * lims[1], text1, fontsize=24, fontweight='bold')
    ax.text(0.1 * diff + lims[0], 0.8 * lims[1], text2, fontsize=24, fontweight='bold')

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r'Biomass Respiration measured (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)', fontsize=14)
    ax.set_ylabel(r'Biomass Respiration predicted (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)', fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.set_aspect('equal')
    plt.tight_layout()
    ticks = np.arange(0, 0.0355, 0.01)

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    plt.show()

    return r2


# Run the individual plots
plot_parity_ols('B', 'Filter', 'darkred', 
    dataF[:,3], X_F, modelF, 0.95,
    label='Filtered',
)

plot_parity_ols('A', 'No Filter', 'darkblue', 
    dataNF[:,3], X_NF, modelNF, 0.95,
    label='Not Filtered',
)


plot_parity_ols('C', 'Pooled data', 'black', 
    y_pool, X_pool, model_pool, 0.95,
    label='Pooled data',

)

