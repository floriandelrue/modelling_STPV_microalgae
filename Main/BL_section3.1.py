# ============================================================
# Introduction
# ============================================================
# This code calibrates the Beer Lambert Model for the three datasets: Filter, 
# No Filter, and all pooled data
# ============================================================


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.odr import ODR, Model, RealData
from scipy.stats import t, f
from itertools import combinations
from math import comb
from collections import defaultdict


def r_squared(data, simu):
    """Coefficient of determination."""
    return 1 - np.sum((data - simu) ** 2) / np.sum((data - np.average(data)) ** 2)


# ---------------------------------------------------------------------------
# Stage-1 helper: per-group k via weighted nonlinear least squares
# (z and I0 treated as exact; only I carries measured uncertainty — see
# earlier discussion on dropping ODR at this stage since std_z was never
# a real measurement)
# ---------------------------------------------------------------------------
def fit_exponential_wls(I, std_I, z, I0, k0=100.0):
    """Fit I = I0*exp(-k*z/100) via weighted NLS. Returns k, std_k."""
    def model(z, k):
        return I0 * np.exp(-k * np.asarray(z) / 100)
    popt, pcov = curve_fit(model, z, I, p0=[k0], sigma=std_I, absolute_sigma=True)
    return popt[0], np.sqrt(pcov[0, 0])


def fit_linear_odr(Y, std_Y, X, std_X, a0=150.0):
    """Fit Y = a*X (no intercept) via ODR. Returns a, std_a, weighted RSS."""
    def model(params, x):
        return params[0] * x
    data = RealData(X, Y, sx=std_X, sy=std_Y)
    out = ODR(data, Model(model), beta0=[a0]).run()
    return out.beta[0], out.sd_beta[0], out.sum_square


# ---------------------------------------------------------------------------
# 1) get_group_k_values — kept, grouping + per-concentration k estimation
# ---------------------------------------------------------------------------
def get_group_k_values(data, Xmax=None, k0=100.0):
    """
    Group raw rows by concentration X, fit k per group.
    Column convention: [X, I0, z, I, std_X, std_I, std_I0, reactor]
    """
    if Xmax is not None:
        data = data[data[:, 0] < Xmax]

    groups = defaultdict(lambda: {'I': [], 'std_I': [], 'I0': [], 'z': [], 'std_X': None})
    for i in range(len(data)):
        g = groups[data[i, 0]]
        g['I'].append(data[i, 3]);  g['std_I'].append(data[i, 5])
        g['I0'].append(data[i, 1]); g['z'].append(data[i, 2])
        g['std_X'] = data[i, 4]

    X_vals, k_vals, std_k_vals, std_X_vals = [], [], [], []
    for key, g in groups.items():
        k, std_k = fit_exponential_wls(np.array(g['I']), np.array(g['std_I']),
                                        np.array(g['z']), np.array(g['I0']), k0)
        X_vals.append(key); k_vals.append(k)
        std_k_vals.append(std_k); std_X_vals.append(g['std_X'])

    return (np.array(X_vals), np.array(k_vals),
            np.array(std_k_vals), np.array(std_X_vals))


# ---------------------------------------------------------------------------
# 2) estimate_Ea — works on any raw dataset: data_NF, data_F, or pooled
#    (e.g. np.vstack([data_NF, data_F]))
# ---------------------------------------------------------------------------
def estimate_Ea(data, Xmax=1.5, a0=150.0, k0=100.0):
    """
    Estimate the specific extinction coefficient Ea from raw data.

    Returns
    -------
    Ea, std_Ea : fitted slope and its standard error (ODR, k = Ea*X)
    r2         : R² of the group-level fit (k_vals vs Ea*X_vals)
    X_vals, k_vals, std_k_vals, std_X_vals : underlying group-level data,
        useful for downstream plotting (k vs X, parity, etc.)
    """
    X_vals, k_vals, std_k_vals, std_X_vals = get_group_k_values(data, Xmax=Xmax, k0=k0)
    Ea, std_Ea, _ = fit_linear_odr(k_vals, std_k_vals, X_vals, std_X_vals, a0)
    r2 = r_squared(k_vals, Ea * X_vals)

    print(f"Ea = {Ea:.2f} ± {std_Ea:.2f}, R² = {r2:.4f}, n_groups = {len(X_vals)}")

    return Ea, std_Ea, r2, X_vals, k_vals, std_k_vals, std_X_vals

# ---------------------------------------------------------------------------
# 3) Parametric F-test (omnibus, not directional): separate slopes vs one
#    pooled slope
# ---------------------------------------------------------------------------
def f_test_Ea(data1, data2, Xmax=1.5, a0=150.0, alpha=0.05):
    """
    F-test comparing two separately-fitted Ea slopes against a single pooled
    slope fit to the combined group-level (k, X) data from both conditions.
    """
    X1, k1, std_k1, std_X1 = get_group_k_values(data1, Xmax=Xmax)
    X2, k2, std_k2, std_X2 = get_group_k_values(data2, Xmax=Xmax)
    n1, n2 = len(X1), len(X2)

    a1, std_a1, RSS1 = fit_linear_odr(k1, std_k1, X1, std_X1, a0)
    a2, std_a2, RSS2 = fit_linear_odr(k2, std_k2, X2, std_X2, a0)

    X_all = np.concatenate([X1, X2]); k_all = np.concatenate([k1, k2])
    std_k_all = np.concatenate([std_k1, std_k2]); std_X_all = np.concatenate([std_X1, std_X2])
    a_pooled, std_a_pooled, RSS_pooled = fit_linear_odr(k_all, std_k_all, X_all, std_X_all, a0)

    df_num = 1                       # one restriction: pooled vs 2 separate slopes
    df_den = n1 + n2 - 2              # total groups minus 2 estimated slopes

    F_stat = ((RSS_pooled - (RSS1 + RSS2)) / df_num) / ((RSS1 + RSS2) / df_den)
    p_value = 1 - f.cdf(F_stat, df_num, df_den)

    print(f"Ea (condition 1): {a1:.2f} ± {std_a1:.2f}, RSS1 = {RSS1:.4f}  (n_groups={n1})")
    print(f"Ea (condition 2): {a2:.2f} ± {std_a2:.2f}, RSS2 = {RSS2:.4f}  (n_groups={n2})")
    print(f"Pooled Ea: {a_pooled:.2f} ± {std_a_pooled:.2f}, RSS_pooled = {RSS_pooled:.4f}")
    print(f"F-statistic: {F_stat:.4f}, df = ({df_num},{df_den}), p-value: {p_value:.4f}")
    if p_value < alpha:
        print(f"→ SIGNIFICANT (p < {alpha})")
    else:
        print(f"→ NOT significant (p ≥ {alpha})")

    return F_stat, p_value, a1, std_a1, a2, std_a2, a_pooled, std_a_pooled


# ===========================================================================
# RUN
# ===========================================================================
data_F = np.loadtxt('data_BL_section3.1_F.csv', delimiter=';', dtype=np.float64)
data_F[data_F == 0] = 1e-05
data_NF = np.loadtxt('data_BL_section3.1_NF.csv', delimiter=';', dtype=np.float64)
data_NF[data_NF == 0] = 1e-05

# data_NF = data_NF[data_NF[:,1] >= 1606]

# Individual estimates
Ea_NF, std_Ea_NF, r2_NF, X_NF, k_NF, std_k_NF, std_X_NF = estimate_Ea(data_NF, Xmax=1.5)
Ea_F,  std_Ea_F,  r2_F,  X_F,  k_F,  std_k_F,  std_X_F  = estimate_Ea(data_F,  Xmax=1.5)

# Pooled estimate (e.g. for reporting a single "no significant difference" Ea)
data_pooled = np.vstack([data_NF, data_F])
Ea_pooled, std_Ea_pooled, r2_pooled, *_ = estimate_Ea(data_pooled, Xmax=1.5)


# Omnibus F-test
F_stat, p_f, *_ = f_test_Ea(data_NF, data_F, Xmax=1.5)

# ---------------------------------------------------------------------------
# Parity plot (measured vs predicted I, using every raw measurement)
# ---------------------------------------------------------------------------
def plot_parity_I(panel_label1, panel_label2, color_plot, data, a, std_a, Xmax=1.5, confidence=0.95, std_z=0.2/100):
    if Xmax is not None:
        data = data[data[:, 0] < Xmax]
    X, I0, z, I_meas = data[:,0], data[:,1], data[:,2], data[:,3]
    std_X, std_I, std_I0 = data[:,4], data[:,5], data[:,6]

    k_eff = a * X * z / 100
    I_pred = I0 * np.exp(-k_eff)
    dI_dI0 = np.exp(-k_eff)
    dI_da  = I0*np.exp(-k_eff)*(-X*z/100)
    dI_dX  = I0*np.exp(-k_eff)*(-a*z/100)
    dI_dz  = I0*np.exp(-k_eff)*(-a*X/100)
    std_I_pred = np.sqrt((dI_dI0*std_I0)**2 + (dI_da*std_a)**2 + (dI_dX*std_X)**2 + (dI_dz*std_z)**2)
    n = len(X)
    t_crit = t.ppf((1+confidence)/2, n-1)
    CI = t_crit * std_I_pred

    fig, ax = plt.subplots(figsize=(6,6))
    lims = [min(I_meas.min(), I_pred.min()), max(I_meas.max(), I_pred.max())]
    margin = 0.1*(lims[1]-lims[0]); lims = [lims[0]-margin, lims[1]+margin]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect parity')
    # ax.fill_between(lims,
                    # [l - t_crit*np.mean(std_I_pred) for l in lims],
                    # [l + t_crit*np.mean(std_I_pred) for l in lims],
                    # alpha=0.15, color='steelblue', label=f'{int(confidence*100)}% CI')
    ax.errorbar(I_meas, I_pred, xerr=std_I, yerr=CI, fmt='o', color=color_plot,
                ecolor='gray', ms=6, elinewidth=1, capsize=3, alpha=0.6, label='Data')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r'I measured (µmol·m$\mathregular{^{-2}}$·s$\mathregular{^{-1}}$)', fontsize=20)
    ax.set_ylabel(r'I predicted (µmol·m$\mathregular{^{-2}}$·s$\mathregular{^{-1}}$)', fontsize=20)
    diff = lims[1]-lims[0]
    ax.text(0.1*diff+lims[0], 0.9*lims[1], panel_label1, fontsize=22, fontweight='bold')
    ax.text(0.1*diff+lims[0], 0.8*lims[1], panel_label2, fontsize=22, fontweight='bold')
    ax.tick_params(labelsize=13)

    ticks = np.arange(0, 3505, 500)

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.show()

    r2 = r_squared(I_meas, I_pred)
    print(f"R² (all raw I, {panel_label2}) = {r2:.3f}, n = {n}")
    return r2

# ---------------------------------------------------------------------------
# k vs X figure with linear fits overlaid
# ---------------------------------------------------------------------------
def plot_k_vs_X(data1, data2, a1, a2, label1='No Filter', label2='Filter', Xmax=1.5):
    X1, k1, std_k1, std_X1 = get_group_k_values(data1, Xmax=Xmax)
    X2, k2, std_k2, std_X2 = get_group_k_values(data2, Xmax=Xmax)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.errorbar(X1, k1, yerr=std_k1, xerr=std_X1, fmt='o', color='darkblue', capsize=3, label=label1)
    ax.errorbar(X2, k2, yerr=std_k2, xerr=std_X2, fmt='o', color='darkred', capsize=3, label=label2)
    X_range = np.linspace(0, Xmax, 100)
    ax.plot(X_range, a1*X_range, '--', color='darkblue')
    ax.plot(X_range, a2*X_range, '--', color='darkred')
    ax.set_xlabel(r'X (g·L$\mathregular{^{-1}}$)', fontsize=20)
    ax.set_ylabel(r'$\mathregular { E_{tot} \ (m^{-1})} $', fontsize=20)
    ax.legend(fontsize=20)
    ax.tick_params(labelsize =14)
    plt.tight_layout()
    plt.show()
    
    

plot_k_vs_X(data_NF, data_F, Ea_NF, Ea_F)
r2_NF = plot_parity_I("A", "No Filter", 'darkblue', data_NF, Ea_NF, std_Ea_NF, Xmax=1.5)
r2_F  = plot_parity_I("B", "Filter", 'darkred', data_F,  Ea_F,  std_Ea_F,  Xmax=1.5)
r2_pooled = plot_parity_I("C", "Pooled Data", 'black', data_pooled, Ea_pooled, std_Ea_pooled, Xmax = 1.5)