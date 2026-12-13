# ============================================================
# Introduction
# ============================================================
# This code calibrates the biomass productivity Model for the three datasets: Filter, 
# No Filter, and all pooled data
# ============================================================




import matplotlib.pyplot as plt

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import f as f_dist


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

# --- Function for the dependency of the productivity to temperature ---

def Phi_temp(T_min, T_opt, T_max, Temp):
    num = (Temp - T_max) * ((Temp - T_min) ** 2)
    denum = (T_opt - T_min) * ((T_opt - T_min) * (Temp - T_opt) - (T_opt - T_max) * (T_opt + T_min - 2 * Temp))
    result = num / denum
    return np.where((Temp > T_max) | (Temp < T_min), 0.0, result)


# --- Function for the dependency of the productivity to light intensity ---

def Phi_I(P_max,alpha,I_opt,I):
    return (I)/(I+P_max/alpha*((I/I_opt-1)**2))

# --- Function for the full biomass productivity model ---

def model(params, T_min,T_opt,T_max, P_max,alpha,I_opt):
    Temp, I = params
    return P_max*Phi_temp(T_min,T_opt,T_max,Temp)*Phi_I(P_max,alpha,I_opt,I)


# Combine Temperature and Light intensity into a 2D array for X and
# the Experimental Productivities Values for Y
x_F,  y_F  = [dataF[:,0],  dataF[:,1]],  dataF[:,2]
x_NF, y_NF = [dataNF[:,0], dataNF[:,1]], dataNF[:,2]

guess = [5.0, 30.0, 45.0, 0.125, 0.005, 200]
bounds = ((0,25,40,0,0,0),(10,40,50,0.15,0.05,1000))


p = len(guess)   # number of parameters

# ── 1. separate fits ─────────────────────────────────────────────────────────
popt_F,  pcov_F = curve_fit(model, x_F,  y_F,  p0=guess, maxfev=10000, bounds = bounds)
popt_NF, pcov_NF = curve_fit(model, x_NF, y_NF, p0=guess, maxfev=10000, bounds = bounds)

RSS_F  = np.sum((y_F  - model(x_F,  *popt_F))  ** 2)
RSS_NF = np.sum((y_NF - model(x_NF, *popt_NF)) ** 2)
RSS_sep = RSS_F + RSS_NF
R2_F = r_squared(y_F, model(x_F, *popt_F))
R2_NF = r_squared(y_NF, model(x_NF, *popt_NF))

df_sep = (len(y_F) + len(y_NF)) - 2 * p   # degrees of freedom, unconstrained

# ── 2. pooled fit (one set of shared parameters) ─────────────────────────────
x_pool = [np.concatenate([dataF[:,0],  dataNF[:,0]]),
          np.concatenate([dataF[:,1],  dataNF[:,1]])]
y_pool = np.concatenate([y_F, y_NF])

popt_pool, pcov_pool = curve_fit(model, x_pool, y_pool, p0=guess, maxfev=10000, bounds = bounds)
RSS_pool = np.sum((y_pool - model(x_pool, *popt_pool)) ** 2)
R2_pool = r_squared(y_pool, model(x_pool, *popt_pool))

df_pool = len(y_pool) - p                  # degrees of freedom, constrained

# ── 3. F-test to test if the two models are different (No Filter vs Filter)────────────────────────────────────────────────────────────────
df_num = df_pool - df_sep                  # extra constraints = p
df_den = df_sep

F_stat = ((RSS_pool - RSS_sep) / df_num) / (RSS_sep / df_den)
p_value = 1 - f_dist.cdf(F_stat, df_num, df_den)

# ── 4. results ───────────────────────────────────────────────────────────────
print("=== Separate fits ===")
print(f"  Filtered   params: {np.round(popt_F,  7)}")
print(f"R2_filtered = {R2_F:.5f}")
print(f"  Unfiltered params: {np.round(popt_NF, 7)}")
print(f"R2_Unfiltered = {R2_NF:.5f}")
print(f"  RSS_sep = {RSS_sep:.6f}  (df = {df_sep})")

print("\n=== Pooled fit ===")
print(f"  Shared params: {np.round(popt_pool, 7)}")
print(f"R2_pool = {R2_pool:.5f}")
print(f"  RSS_pool = {RSS_pool:.6f}  (df = {df_pool})")
print("\n=== F-test ===")
print(f"  F({df_num}, {df_den}) = {F_stat:.4f}")
print(f"  p-value = {p_value:.4f}")
alpha = 0.05
if p_value < alpha:
    print(f"  → Systems are SIGNIFICANTLY DIFFERENT (p < {alpha})")
else:
    print(f"  → No significant difference detected (p ≥ {alpha})")

print(f"  R2 Not Filtered = {R2_NF:.4f} ")
print(f"  R2 Filtered = {R2_F:.4f} ")
print(f"  R2 Pool = {R2_pool:.4f} ")


# ── 5. plots ───────────────────────────────────────────────────────────────

def plot_parity_curvefit(text1, text2, Y, params, popt, pcov, model_func, plot_color, confidence=0.95, label=None,
                          xlabel='Measured', ylabel='Predicted', title=None):
    """
    Parity plot for a curve_fit model, with confidence
    interval on predictions propagated from the parameter covariance matrix
    (delta method), using a numerical Jacobian.

    Parameters
    ----------
    Y          : measured data (1D array)
    params     : list of input arrays, e.g. [Temp, I]
    popt, pcov : fit results from curve_fit
    model_func : the model function, called as model_func(params, *popt)
    confidence : confidence level (default 0.95)
    """
    Y_pred = model_func(params, *popt)


    # --- Residual-based uncertainty (same method as for final biomass) ---
    residuals = Y_pred - Y
    pred_std = np.sqrt(np.var(residuals))        
    std_Y_pred = pred_std * np.ones_like(Y_pred)  

    r2 = r_squared(Y, Y_pred)

    fig, ax = plt.subplots(figsize=(6, 6))

    lims = [min(Y.min(), Y_pred.min()), max(Y.max(), Y_pred.max())]
    margin = 0.1 * (lims[1] - lims[0])
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect parity')


    ax.errorbar(Y, Y_pred, yerr=std_Y_pred,
                fmt='o', color=plot_color, ecolor='gray', ms = 8,
                elinewidth=1, capsize=3, label=label or 'Data points')

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=16)
    # ax.set_title(title or f'Parity plot — R² = {r2:.4f}', fontweight='bold')
    # ax.legend()
    diff = lims[1] - lims[0]
    
    ax.text(0.1*diff+lims[0],0.9*lims[1],text1, fontsize = 24, fontweight = 'bold')
    ax.text(0.1*diff+lims[0],0.8*lims[1],text2, fontsize = 24, fontweight = 'bold')

    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    ticks = np.arange(0, 0.155, 0.05)

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    plt.show()

    return r2

# ============================================================
# Run for each datasets: No Filter, Filter, pooled
# ============================================================


r2_NF = plot_parity_curvefit('A','No Filter',  
    y_NF, x_NF, popt_NF, pcov_NF, model, 'darkblue',
    label='Not Filtered',
    xlabel=r'Productivity measured (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    ylabel=r'Productivity predicted (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    title='Parity plot, productivity model (Not Filtered)')

r2_F = plot_parity_curvefit('B', 'Filter', 
    y_F, x_F, popt_F, pcov_F, model, 'darkred',
    label='Filtered',
    xlabel=r'Productivity measured (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    ylabel=r'Productivity predicted (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    title='Parity plot, productivity model (Filtered)')



r2_pooled = plot_parity_curvefit('C', 'Pooled data', 
    y_pool, x_pool, popt_pool, pcov_pool, model, 'black',
    label='Pooled data',
    xlabel=r'Productivity measured (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    ylabel=r'Productivity predicted (g·g$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)',
    title='Parity plot, productivity model (Pooled)')

