
# ============================================================
# Introduction
# ============================================================
# This code gathers all the graphs that are used in the Supplemental Information
# ============================================================


import numpy as np
import matplotlib.pyplot as plt


# --- Coefficient Correlation Function ---

def r_squared(data, total):
    data_moy = np.average(data)
    residue = np.sum((data-total)**2)
    sum_squares = np.sum((data-data_moy)**2)
    return 1 - residue/sum_squares

# # ============================================================
# # SI-1: Light Transferred by the lid of the High-Density Cultivation System 
# # HDC 6.10B from CellDeg GmbH (Berlin, Germany)
# # ============================================================
from sklearn.linear_model import LinearRegression
data_lid = np.genfromtxt('CuvetteLid.csv', delimiter=';')

incident_light = data_lid[:,1]
light_after_lid = data_lid[:,0]

incident_light = incident_light.reshape(-1,1)
light_after_lid = light_after_lid.reshape(-1,1)


reg = LinearRegression(fit_intercept = False).fit(incident_light , light_after_lid)


coef= reg.coef_.reshape(1)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(incident_light , light_after_lid, color="black")
ax.plot(range(0,int(np.max(data_lid[:,1]))),coef*range(0,int(np.max(data_lid[:,1]))), linestyle ='--', color = 'darkblue')
ax.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel("Incident Light Intensity (µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
plt.ylabel("Transferred Light Intensity (µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.text(0, 1400, f"Y = {coef[0]:.4f} · X", fontsize=16, fontweight='bold')
ax.text(0, 1200, f"R\u00b2 = {r_squared(light_after_lid, coef*incident_light):.3f} ", fontsize=16, fontweight='bold')

plt.show()

# # ============================================================
# # SI-2: Temperature of the culture in the High-Density Cultivation System 
# # HDC 6.10B from CellDeg GmbH (Berlin, Germany)
# # ============================================================

data_temp = np.genfromtxt('data_temp.csv', delimiter=';')

lightNF = data_temp[:6,0]
tempNF = data_temp[:6,1]
std_lightNF = data_temp[:6,2]
std_tempNF = data_temp[:6,3]

lightF = data_temp[7:,0]
tempF = data_temp[7:,1]
std_lightF = data_temp[7:,2]
std_tempF = data_temp[7:,3]

regNF = LinearRegression(fit_intercept = False).fit(lightNF.reshape(-1,1) , tempNF.reshape(-1,1))
regF = LinearRegression(fit_intercept = False).fit(lightF.reshape(-1,1) , tempF.reshape(-1,1))


coeffNF = regNF.coef_.reshape(1)
coeffF = regF.coef_.reshape(1)

fig, ax = plt.subplots(figsize=(6, 6))
ax.errorbar(lightNF, tempNF, xerr = std_lightNF, yerr = std_tempNF, fmt="o", color="darkblue")
ax.plot(range(0,int(np.max(lightNF))),coeffNF*range(0,int(np.max(lightNF))), linestyle ='--', color = 'blue')
ax.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel("Incident Light Intensity (µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
plt.ylabel("Temperature of the Culture - Ambient Temperature (°C)", fontsize = 12)

ax.text(0, 4.0, f"Y = {coeffNF[0]:.3e} × X", fontsize=16, fontweight='bold')
# ax.text(0, 3.2, f"R\u00b2 = {reg.score(lightNF.reshape(-1,1) , tempNF.reshape(-1,1)):.3f} ", fontsize=16, fontweight='bold')
ax.text(0, 3.2, f"R\u00b2 = {r_squared(tempNF, coeffNF*lightNF):.3f} ", fontsize=16, fontweight='bold')


plt.show()

fig, ax = plt.subplots(figsize=(6, 6))
ax.errorbar(lightF, tempF, xerr = std_lightF, yerr = std_tempF, fmt="o", color="darkred")
ax.plot(range(0,int(np.max(lightF))),coeffF*range(0,int(np.max(lightF))), linestyle ='--', color = 'red')
ax.tick_params(axis='both', which='major', labelsize=16)
plt.xlabel("Incident Light Intensity (µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
plt.ylabel("Temperature of the Culture - Ambient Temperature (°C)", fontsize = 12)

ax.text(0, 4.5, f"Y = {coeffF[0]:.3e} × X", fontsize=16, fontweight='bold')
# ax.text(0, 3.2, f"R\u00b2 = {reg.score(lightF.reshape(-1,1) , tempF.reshape(-1,1)):.3f} ", fontsize=16, fontweight='bold')
ax.text(0, 3.8, f"R\u00b2 = {r_squared(tempF, coeffF*lightF):.3f} ", fontsize=16, fontweight='bold')

plt.show()

# # ============================================================
# # SI-3: Spearman test to determine the correlation between the experimental 
# # values of the respiration to productivity ratio and the other parameters 
# # (biomass productivity, light intensity and temperature)
# # ============================================================

# from scipy import stats

# dataF = np.loadtxt("dataF.csv", delimiter=";", dtype=float)
# dataNF = np.loadtxt("dataNF.csv", delimiter=";", dtype=float)

# res = stats.spearmanr(dataF[:,0], dataF[:,3]/dataF[:,2])
# res2 = stats.spearmanr(dataNF[:,0], dataNF[:,3]/dataNF[:,2])

# res3 = stats.spearmanr(dataF[:,1], dataF[:,3]/dataF[:,2])
# res4 = stats.spearmanr(dataNF[:,1], dataNF[:,3]/dataNF[:,2])


# print("Spearman coefficient with the data at 45°C:")
# print("R/P and Temperature:")
# print("Filter: r_S = ", res.statistic, " ; p-value = ", res.pvalue)
# print("No Filter: r_S = ", res2.statistic, " ; p-value = ", res2.pvalue)
# print("R/P and Light:")
# print("Filter: r_S = ", res3.statistic, " ; p-value = ", res3.pvalue)
# print("No Filter: r_S = ", res4.statistic, " ; p-value = ", res4.pvalue)


# #Exclude T = 45C as the measurements were not accurate

# dataF = dataF[dataF[:,0] != 45]
# dataNF = dataNF[dataNF[:,0] != 45]


# res = stats.spearmanr(dataF[:,0], dataF[:,3]/dataF[:,2])
# res2 = stats.spearmanr(dataNF[:,0], dataNF[:,3]/dataNF[:,2])

# res3 = stats.spearmanr(dataF[:,1], dataF[:,3]/dataF[:,2])
# res4 = stats.spearmanr(dataNF[:,1], dataNF[:,3]/dataNF[:,2])


# print("Spearman coefficient without the data at 45°C:")
# print("R/P and Temperature:")
# print("Filter: r_S = ", res.statistic, " ; p-value = ", res.pvalue)
# print("No Filter: r_S = ", res2.statistic, " ; p-value = ", res2.pvalue)
# print("R/P and Light:")
# print("Filter: r_S = ", res3.statistic, " ; p-value = ", res3.pvalue)
# print("No Filter: r_S = ", res4.statistic, " ; p-value = ", res4.pvalue)

# # ============================================================
# # SI-4: Light attenuation for biomass concentrations over 1.5 g/L 
# # see Beer_Lamber_Fit.py
# # ============================================================

from scipy.odr import ODR, Model, RealData
from scipy.optimize import curve_fit
from collections import defaultdict

data_F = np.loadtxt('dataBL_F.csv', delimiter=';', dtype=np.float64)
data_F[data_F == 0] = 1e-05
data_NF = np.loadtxt('dataBL_NF.csv', delimiter=';', dtype=np.float64)
data_NF[data_NF == 0] = 1e-05
data_pooled = np.vstack([data_NF, data_F])

# ---------------------------------------------------------------------------
# Function that fits Etot for each biomass concentrations tested
# ---------------------------------------------------------------------------
def fit_exponential_Etot(I, std_I, z, I0, E_tot0=100.0):
    """Fit I = I0*exp(-E_tot*z/100) via weighted NLS. Returns E_tot, std_E_tot."""
    def model(z, E_tot):
        return I0 * np.exp(-E_tot * np.asarray(z) / 100)
    popt, pcov = curve_fit(model, z, I, p0=[E_tot0], sigma=std_I, absolute_sigma=True)
    return popt[0], np.sqrt(pcov[0, 0])

# ---------------------------------------------------------------------------
# Function that fits using orthogonal distance regression (ODR)
# ---------------------------------------------------------------------------

def fit_linear_Ea(E_tot, std_E_tot, E_a, std_E_a, a0=150.0):
    """Fit E_tot = E_a*E_a (no intercept) via ODR. Returns E_a, std_E_a, weighted RSS."""
    def model(params, E_a):
        return params[0] * E_a
    data = RealData(E_a, E_tot, sx=std_E_a, sy=std_E_tot)
    out = ODR(data, Model(model), beta0=[a0]).run()
    return out.beta[0], out.sd_beta[0], out.sum_square


# ---------------------------------------------------------------------------
# 1) Function that get the Etot for each concentration X
# ---------------------------------------------------------------------------
def get_group_E_tot_values(data, Xmax=None, E_tot0=100.0):
    """
    Group raw rows by concentration X, fit E_tot per group.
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

    X_vals, E_tot_vals, std_E_tot_vals, std_X_vals = [], [], [], []
    for E_totey, g in groups.items():
        E_tot, std_E_tot = fit_exponential_Etot(np.array(g['I']), np.array(g['std_I']),
                                        np.array(g['z']), np.array(g['I0']), E_tot0)
        X_vals.append(E_totey); E_tot_vals.append(E_tot)
        std_E_tot_vals.append(std_E_tot); std_X_vals.append(g['std_X'])

    return (np.array(X_vals), np.array(E_tot_vals),
            np.array(std_E_tot_vals), np.array(std_X_vals))



# ---------------------------------------------------------------------------
# Monod (saturating) model fit, and linear-vs-Monod comparison
# ---------------------------------------------------------------------------
def fit_monod_odr(k, std_k, X, std_X, kmax0=200.0, Ks0=0.5):
    """Fit k = kmax * X / (Ks + X) via ODR. Returns beta=[kmax,Ks], sd_beta, weighted RSS."""
    def model(params, x):
        kmax, Ks = params
        return kmax * x / (Ks + x)
    data = RealData(X, k, sx=std_X, sy=std_k)
    out = ODR(data, Model(model), beta0=[kmax0, Ks0]).run()
    return out.beta, out.sd_beta, out.sum_square

def compare_linear_vs_monod(data, label, kmax0=200.0, Ks0=0.5, a0=150.0):
    """Fit linear and Monod models to the FULL concentration range, compare via AIC and R²."""
    X, k, std_k, std_X = get_group_E_tot_values(data, Xmax=None)
    a_lin, std_a_lin, chi2_lin = fit_linear_Ea(k, std_k, X, std_X, a0)
    beta_monod, sd_monod, chi2_monod = fit_monod_odr(k, std_k, X, std_X, kmax0, Ks0)



    # R² for each model, computed on the same (k vs X) data
    k_pred_lin = a_lin * X
    k_pred_monod = beta_monod[0] * X / (beta_monod[1] + X)
    r2_lin = r_squared(k, k_pred_lin)
    r2_monod = r_squared(k, k_pred_monod)

    print(f"--- {label} (full range, n={len(X)}) ---")
    print(f"Linear:  Ea = {a_lin:.2f} ± {std_a_lin:.2f}, chi2 = {chi2_lin:.1f}, R² = {r2_lin:.4f}")
    print(f"Monod:   kmax = {beta_monod[0]:.2f} ± {sd_monod[0]:.2f}, "
          f"Ks = {beta_monod[1]:.3f} ± {sd_monod[1]:.3f}, chi2 = {chi2_monod:.1f}, R² = {r2_monod:.4f}")

    print(f"ΔR² (Monod − linear) = {r2_monod - r2_lin:.4f}\n")

    return a_lin, beta_monod, X, k, std_k, std_X, r2_lin, r2_monod

# ---------------------------------------------------------------------------
# S5. Figure: full-range k(X), linear vs Monod, both conditions
# ---------------------------------------------------------------------------
def plot_full_range_comparison(data1, data2, a1, a2, beta1, beta2,
                                 label1='No Filter', label2='Filter'):
    X1, k1, std_k1, std_X1 = get_group_E_tot_values(data1, Xmax=None)
    X2, k2, std_k2, std_X2 = get_group_E_tot_values(data2, Xmax=None)
    fig, ax = plt.subplots(figsize=(7,5.5))
    ax.errorbar(X1, k1, yerr=std_k1, xerr=std_X1, fmt='o', color='darkblue', capsize=3, label=f'{label1} (data)')
    ax.errorbar(X2, k2, yerr=std_k2, xerr=std_X2, fmt='o', color='darkred', capsize=3, label=f'{label2} (data)')
    X_range = np.linspace(0, max(X1.max(), X2.max())*1.05, 200)
    ax.plot(X_range, a1*X_range, '--', color='darkblue', alpha=0.6, label=f'{label1} linear fit')
    ax.plot(X_range, a2*X_range, '--', color='darkred', alpha=0.6, label=f'{label2} linear fit')
    ax.plot(X_range, beta1[0]*X_range/(beta1[1]+X_range), '-', color='darkblue', label=f'{label1} Monod fit')
    ax.plot(X_range, beta2[0]*X_range/(beta2[1]+X_range), '-', color='darkred', label=f'{label2} Monod fit')
    ax.set_xlabel('X (g·L\u207b\u00b9)', fontsize=20)
    ax.set_ylabel('$\mathregular {E_{tot} \ (m^{-1})} $', fontsize=20)
    ax.legend(fontsize=12)
    ax.tick_params(labelsize =14)
    plt.tight_layout()
    plt.show()


a_lin_NF, beta_monod_NF, X_NF, k_NF, std_k_NF, std_X_NF, r2_lin_NF, r2_monod_NF = compare_linear_vs_monod(data_NF, "No Filter")
a_lin_F,  beta_monod_F,  X_F,  k_F,  std_k_F,  std_X_F, r2_lin_F, r2_monod_F  = compare_linear_vs_monod(data_F,  "Filter")


X_range = np.linspace(0.05, X_NF.max(), 15)
z_range = np.linspace(0.5, 10, 10)   # match real sampling grid



plot_full_range_comparison(data_NF, data_F, a_lin_NF, a_lin_F, beta_monod_NF, beta_monod_F)

# # ============================================================
# # SI-5: Oximetric results (Photosynthesis-Irradiance curves)
# # ============================================================

data = np.loadtxt("data_respiro.csv", delimiter=";", dtype=float)

for temp in range(10,50,5):


    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(data[data[:,0] == temp][:,1], data[data[:,0] == temp][:,2],
                marker='o', color='darkblue',
                linewidth=1, s=100, label="No Filter")
    ax.scatter(data[data[:,0] == temp][:,3], data[data[:,0] == temp][:,4],
                marker='D', color='red',
                linewidth=1, s=100, label="570nm Filter")

    plt.title(f'{chr(int(0.2*temp+63))}', fontweight='bold', loc = 'right', fontsize = 20)
    ax.set_xlabel('Received Light Intensity (µmol·m\u207b\u00b2·s\u207b\u00b9)', fontsize = 18)
    ax.set_ylabel('Biomass Productivity (g·g\u207b\u00b9·h\u207b\u00b9)', fontsize = 18)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    x_position = 0.82 * xlim[1] + 0.18 * xlim[0]
    y_position = 0.88 * ylim[1] + 0.12 * ylim[0]
    ax.text(x_position, y_position,f"{temp}°C", fontweight='bold',fontsize = 20)
    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.tight_layout()
    # plt.legend()
    plt.show()  

# ============================================================
# SI-6: Sensitivity analysis on alpha
# ============================================================



# ============================================================
# Growth model parameters 
# ============================================================

# --- Temperature dependency ---
T_min_NF, T_opt_NF, T_max_NF = 0.0, 31.8, 45.7  # °C
T_min_F,  T_opt_F,  T_max_F  = 0.0, 28.7, 42.6  # °C
T_min_pooled,  T_opt_pooled,  T_max_pooled  = 0.0, 29.6, 45.3  # °C

# --- Light dependency ---
I_opt_NF, P_m_NF, alpha_NF = 213, 0.0968, 0.0068751  # µmol/m2/s, g/g/h, h/g/g
I_opt_F,  P_m_F,  alpha_F  = 334, 0.112, 0.00369
I_opt_pooled,  P_m_pooled,  alpha_pooled  = 279, 0.100, 0.00438

# --- Light respiration (biomass loss during light / short-dark periods) ---


biomass_loss_light_temp_NF, biomass_loss_light_cst_NF = 0.00928, -0.12773
biomass_loss_light_light_NF, biomass_loss_light_cst2_NF = 0.000058, 0.001787

biomass_loss_light_temp_F, biomass_loss_light_cst_F = 0.005398, -0.061367
biomass_loss_light_light_F, biomass_loss_light_cst2_F = 0.000095, 0.000427

biomass_loss_light_temp_pooled, biomass_loss_light_cst_pooled = 0.007498, -0.096655
biomass_loss_light_light_pooled, biomass_loss_light_cst2_pooled = 0.000077, 0.001005

# --- Light absorption (Beer-Lambert) ---
Ea_NF = 137.9  # m2/kg
Ea_F = 225.1
Ea_pooled = 148.5  

# ============================================================
# Growth model functions
# ============================================================

def Phi_temp(T_min, T_opt, T_max, Temp):
    """Temperature dependency factor for growth."""
    if Temp > T_max or Temp < T_min:
        return 0.0
    num = (Temp - T_max) * ((Temp - T_min) ** 2)
    denum = (T_opt - T_min) * ((T_opt - T_min) * (Temp - T_opt)
                                - (T_opt - T_max) * (T_opt + T_min - 2 * Temp))
    return num / denum


def Phi_I(Pm, alpha, I_opt, I):
    """Light dependency factor for growth."""
    return I / (I + Pm / alpha * ((I / I_opt - 1) ** 2))


def Beer_Lambert_absorption(X, I0, z, Ea):
    """Light intensity at depth z, attenuated through the culture."""
    return I0 * np.exp(-(Ea * X) * z)

def Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea, T_min, T_opt, T_max, P_m, alpha, I_opt,
                                 biomass_loss_light_temp, biomass_loss_light_light,
                                 biomass_loss_light_cst, biomass_loss_light_cst2,
                                 incident_light):
    """
    Simulates biomass concentration over nb_hours at a fixed incident light
    level (incident_light) and fixed temperature (T_culture),
    returning the final biomass concentration.

    """
    z = np.linspace(0, culture_depth, num=100)
    n_steps = int(3600 / dt * nb_hours)
    X = np.zeros(n_steps)
    phi_temp = Phi_temp(T_min, T_opt, T_max, T_culture)
    X_prev = initial_biomass_concentration

    for i in range(n_steps):
        if incident_light > 0.0:
            I_local = Beer_Lambert_absorption(X_prev, incident_light, z, Ea)
            phi_I = Phi_I(P_m, alpha, I_opt, I_local)
            gross = P_m * phi_I * phi_temp * dt / 3600
            resp = (gross * (biomass_loss_light_cst + biomass_loss_light_temp * T_culture
                              + biomass_loss_light_light * I_local)
                    + biomass_loss_light_cst2 * dt / 3600)

            net = np.sum(gross - resp) / len(z)
            X[i] = X_prev * (1 + net)
        else:

            X[i] = X_prev
        X_prev = X[i]

    return X[-1]

# ============================================================
# R2 vs alpha for the calibration
# ============================================================


dataF = np.loadtxt("dataF.csv", delimiter=";", dtype=float)
dataNF = np.loadtxt("dataNF.csv", delimiter=";", dtype=float)

temp_NF = dataNF[:,0]
light_NF = dataNF[:,1]

temp_F = dataF[:,0]
light_F = dataF[:,1]


temp_pool = np.concatenate([dataF[:,0], dataNF[:,0]])
light_pool = np.concatenate([dataF[:,1], dataNF[:,1]])


measured_prod_NF = dataNF[:,2]

biomass_pred_NF = [P_m_NF*Phi_I(P_m_NF, alpha_NF, I_opt_NF, I)*Phi_temp(T_min_NF, T_opt_NF, T_max_NF, temp) for I, temp in zip(light_NF, temp_NF)]

r2_NF = r_squared(measured_prod_NF, biomass_pred_NF)
print('R2 NF=')
print(r2_NF)

alpha_range_NF = np.linspace(0.25*alpha_NF, 5*alpha_NF, num=50)

r2_alpha_NF = np.zeros(50)



for i, alpha in zip(range(50),alpha_range_NF):
    biomass_pred = [P_m_NF*Phi_I(P_m_NF, alpha, I_opt_NF, I)*Phi_temp(T_min_NF, T_opt_NF, T_max_NF, temp) for I, temp in zip(light_NF, temp_NF)]
    r2_alpha_NF[i] = r_squared(measured_prod_NF, biomass_pred)
    

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_NF,r2_alpha_NF)
ymin = ax.get_ylim()

ax.text(0.012, 0.6, f"Calibrated value = {alpha_NF}", c = 'red', fontsize = 12)

ax.scatter(alpha_NF, r2_NF, marker = 'X', c ='red', s = 100)

ax.set_title("No Filter Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("R\u00b2", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()

measured_prod_F = dataF[:,2]

biomass_pred_F = [P_m_F*Phi_I(P_m_F, alpha_F, I_opt_F, I)*Phi_temp(T_min_F, T_opt_F, T_max_F, temp) for I, temp in zip(light_F, temp_F)]

r2_F = r_squared(measured_prod_F, biomass_pred_F)
print('R2 F=')
print(r2_F)

alpha_range_F = np.linspace(0.25*alpha_F, 5*alpha_F, num=50)

r2_alpha_F = np.zeros(50)



for i, alpha in zip(range(50),alpha_range_F):
    biomass_pred = [P_m_F*Phi_I(P_m_F, alpha, I_opt_F, I)*Phi_temp(T_min_F, T_opt_F, T_max_F, temp) for I, temp in zip(light_F, temp_F)]
    r2_alpha_F[i] = r_squared(measured_prod_F, biomass_pred)
    

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_F,r2_alpha_F)
ymin = ax.get_ylim()

ax.text(0.006, 0.8, f"Calibrated value = {alpha_F}", c = 'red', fontsize = 12)
ax.scatter(alpha_F, r2_F, marker = 'X', c ='red', s = 100)

ax.set_title("Filter Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("R\u00b2", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()



measured_prod_pool = np.concatenate([dataF[:,2],  dataNF[:,2]])

biomass_pred_pool = [P_m_pooled*Phi_I(P_m_pooled, alpha_pooled, I_opt_pooled, I)*Phi_temp(T_min_pooled, T_opt_pooled, T_max_pooled, temp) for I, temp in zip(light_pool, temp_pool)]

r2_pool = r_squared(measured_prod_pool, biomass_pred_pool)
print('R2 pooled=')
print(r2_pool)

alpha_range_pool = np.linspace(0.25*alpha_pooled, 5*alpha_pooled, num=50)

r2_alpha_pool = np.zeros(50)



for i, alpha in zip(range(50),alpha_range_pool):
    biomass_pred = [P_m_pooled*Phi_I(P_m_pooled, alpha, I_opt_pooled, I)*Phi_temp(T_min_pooled, T_opt_pooled, T_max_pooled, temp) for I, temp in zip(light_pool, temp_pool)]
    r2_alpha_pool[i] = r_squared(measured_prod_pool, biomass_pred)
    

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_pool,r2_alpha_pool)
ymin = ax.get_ylim()

ax.text(0.007, 0.65, f"Calibrated value = {alpha_pooled}", c = 'red', fontsize = 12)
ax.scatter(alpha_pooled, r2_pool, marker = 'X', c ='red', s = 100)
# ax.vlines(0.00079415, ymin[0], r2_pool, colors='green')   
ax.set_title("Pooled Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("R\u00b2", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()

# --- R2 for alpha recalibrated from the culture tests ---

biomass_pred = [P_m_NF*Phi_I(P_m_NF, 0.00104426, I_opt_NF, I)*Phi_temp(T_min_NF, T_opt_NF, T_max_NF, temp) for I, temp in zip(light_NF, temp_NF)]

print("R2 for alpha recalibrated from the culture tests, no filter:")
print(r_squared(measured_prod_NF, biomass_pred))

biomass_pred = [P_m_F*Phi_I(P_m_F, 0.00154954, I_opt_F, I)*Phi_temp(T_min_F, T_opt_F, T_max_F, temp) for I, temp in zip(light_F, temp_F)]

print("R2 for alpha recalibrated from the culture tests, filter:")
print(r_squared(measured_prod_F, biomass_pred))

biomass_pred = [P_m_pooled*Phi_I(P_m_pooled, 0.00079415, I_opt_pooled, I)*Phi_temp(T_min_pooled, T_opt_pooled, T_max_pooled, temp) for I, temp in zip(light_pool, temp_pool)]

print("R2 for alpha recalibrated from the culture tests, pooled:")
print(r_squared(measured_prod_pool, biomass_pred))

# --- R2 range for alpha in the range [0.5:2.0] of the calibrated value ---

biomass_pred_half = [P_m_NF*Phi_I(P_m_NF, 0.5*alpha_NF, I_opt_NF, I)*Phi_temp(T_min_NF, T_opt_NF, T_max_NF, temp) for I, temp in zip(light_NF, temp_NF)]
biomass_pred_twice = [P_m_NF*Phi_I(P_m_NF, 2.0*alpha_NF, I_opt_NF, I)*Phi_temp(T_min_NF, T_opt_NF, T_max_NF, temp) for I, temp in zip(light_NF, temp_NF)]

print("R2 for 0.5*alpha in % of R2 for calibrated value, no filter:")
print(r_squared(measured_prod_NF, biomass_pred_half)/r2_NF * 100)
print("R2 for 2.0*alpha in % of R2 for calibrated value, no filter:")
print(r_squared(measured_prod_NF, biomass_pred_twice)/r2_NF * 100)

biomass_pred_half = [P_m_F*Phi_I(P_m_F, 0.5*alpha_F, I_opt_F, I)*Phi_temp(T_min_F, T_opt_F, T_max_F, temp) for I, temp in zip(light_F, temp_F)]
biomass_pred_twice = [P_m_F*Phi_I(P_m_F, 2.0*alpha_F, I_opt_F, I)*Phi_temp(T_min_F, T_opt_F, T_max_F, temp) for I, temp in zip(light_F, temp_F)]

print("R2 for 0.5*alpha in % of R2 for calibrated value, filter:")
print(r_squared(measured_prod_F, biomass_pred_half)/r2_F * 100)
print("R2 for 2.0*alpha in % of R2 for calibrated value, filter:")
print(r_squared(measured_prod_F, biomass_pred_twice)/r2_F * 100)

biomass_pred_half = [P_m_pooled*Phi_I(P_m_pooled, 0.5*alpha_pooled, I_opt_pooled, I)*Phi_temp(T_min_pooled, T_opt_pooled, T_max_pooled, temp) for I, temp in zip(light_pool, temp_pool)]
biomass_pred_twice = [P_m_pooled*Phi_I(P_m_pooled, 2.0*alpha_pooled, I_opt_pooled, I)*Phi_temp(T_min_pooled, T_opt_pooled, T_max_pooled, temp) for I, temp in zip(light_pool, temp_pool)]

print("R2 for 0.5*alpha in % of R2 for calibrated value, pooled:")
print(r_squared(measured_prod_pool, biomass_pred_half)/r2_pool * 100)
print("R2 for 2.0*alpha in % of R2 for calibrated value, pooled:")
print(r_squared(measured_prod_pool, biomass_pred_twice)/r2_pool * 100)



# ============================================================
# Biomass production results vs alpha for the calibration
# ============================================================

# --- Biomass Production Function ---

def Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea, T_min, T_opt, T_max, P_m, alpha, I_opt,
                                 biomass_loss_light_temp, biomass_loss_light_light,
                                 biomass_loss_light_cst, biomass_loss_light_cst2,
                                 incident_light):
    """
    Simulates biomass concentration over nb_hours at a fixed incident light
    level (incident_light) and fixed temperature (T_culture),
    returning the final biomass concentration.

    """
    z = np.linspace(0, culture_depth, num=100)
    n_steps = int(3600 / dt * nb_hours)
    X = np.zeros(n_steps)
    phi_temp = Phi_temp(T_min, T_opt, T_max, T_culture)
    X_prev = initial_biomass_concentration

    for i in range(n_steps):
        if incident_light > 0.0:
            I_local = Beer_Lambert_absorption(X_prev, incident_light, z, Ea)
            phi_I = Phi_I(P_m, alpha, I_opt, I_local)
            gross = P_m * phi_I * phi_temp * dt / 3600
            resp = (gross * (biomass_loss_light_cst + biomass_loss_light_temp * T_culture
                              + biomass_loss_light_light * I_local)
                    + biomass_loss_light_cst2 * dt / 3600)

            net = np.sum(gross - resp) / len(z)
            X[i] = X_prev * (1 + net)
        else:

            X[i] = X_prev
        X_prev = X[i]

    return X[-1]

# ============================================================
# Fixed simulation settings
# ============================================================
dt = 3600              # s, simulation time step 1h
culture_depth = 0.20  # m, depth of the culture 
nb_hours = 100

T_culture = 30  # °C temperature of the culture
initial_biomass_concentration = 0.1 # g/L
incident_light = 100 # µmol/m2/s


X_NF = np.array([Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, P_m_NF, alpha, I_opt_NF,
                                 biomass_loss_light_temp_NF, biomass_loss_light_light_NF,
                                 biomass_loss_light_cst_NF, biomass_loss_light_cst2_NF,
                                 incident_light) for alpha in alpha_range_NF])

X_F = np.array([Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, P_m_F, alpha, I_opt_F,
                                 biomass_loss_light_temp_F, biomass_loss_light_light_F,
                                 biomass_loss_light_cst_F, biomass_loss_light_cst2_F,
                                 incident_light) for alpha in alpha_range_F])

X_pooled = np.array([Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, P_m_pooled, alpha, I_opt_pooled,
                                 biomass_loss_light_temp_pooled, biomass_loss_light_light_pooled,
                                 biomass_loss_light_cst_pooled, biomass_loss_light_cst2_pooled,
                                 incident_light) for alpha in alpha_range_pool])

X_NF_calib = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, P_m_NF, alpha_NF, I_opt_NF,
                                 biomass_loss_light_temp_NF, biomass_loss_light_light_NF,
                                 biomass_loss_light_cst_NF, biomass_loss_light_cst2_NF,
                                 incident_light) 


X_F_calib = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, P_m_F, alpha_F, I_opt_F,
                                 biomass_loss_light_temp_F, biomass_loss_light_light_F,
                                 biomass_loss_light_cst_F, biomass_loss_light_cst2_F,
                                 incident_light)


X_pooled_calib = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, P_m_pooled, alpha_pooled, I_opt_pooled,
                                 biomass_loss_light_temp_pooled, biomass_loss_light_light_pooled,
                                 biomass_loss_light_cst_pooled, biomass_loss_light_cst2_pooled,
                                 incident_light)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_NF,X_NF-0.1)
ymin = ax.get_ylim()

ax.text(0.01, 0.6, "Productivity for the calibrated value = ", c = 'red', fontsize = 12)
ax.text(0.02, 0.54, f"{X_NF_calib:.3f} (g·L\u207b\u00b9·d\u207b\u00b9)", c = 'red', fontsize = 12)

ax.scatter(alpha_NF, X_NF_calib-0.1, marker = 'X', c ='red', s = 100) 
ax.set_title("No Filter Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("Biomass Productivity (g·L\u207b\u00b9·d\u207b\u00b9)", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()



fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_F,X_F - 0.1)
ymin = ax.get_ylim()
ax.text(0.005, 0.34, "Productivity for the calibrated value = ", c = 'red', fontsize = 12)
ax.text(0.01, 0.3, f"{X_F_calib:.3f} g·L\u207b\u00b9·d\u207b\u00b9", c = 'red', fontsize = 12)

ax.scatter(alpha_F, X_F_calib-0.1, marker = 'X', c ='red', s = 100) 
ax.set_title("Filter Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("Biomass Productivity (g·L\u207b\u00b9·d\u207b\u00b9)", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()




fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(alpha_range_pool, X_pooled - 0.1)
ymin = ax.get_ylim()
ax.text(0.006, 0.5, "Productivity for the calibrated value = ", c = 'red', fontsize = 12)
ax.text(0.012, 0.45, f"{X_pooled_calib:.3f} g·L\u207b\u00b9·d\u207b\u00b9", c = 'red', fontsize = 12)
ax.scatter(alpha_pooled, X_pooled_calib-0.1, marker = 'X', c ='red', s = 100)  
ax.set_title("Pooled Dataset", fontsize = 16)
ax.set_xlabel("$\\alpha$ (g·g\u207b\u00b9·h\u207b\u00b9)/(µmol·m\u207b\u00b2·s\u207b\u00b9)", fontsize = 16)
ax.set_ylabel("Biomass Productivity (g·L\u207b\u00b9·d\u207b\u00b9)", fontsize = 16)
ax.tick_params(axis='both', which='major', labelsize=16)
plt.show()

# --- Prod range for alpha in the range [0.5:2.0] of the calibrated value ---

X_NF_half = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, P_m_NF, 0.5*alpha_NF, I_opt_NF,
                                 biomass_loss_light_temp_NF, biomass_loss_light_light_NF,
                                 biomass_loss_light_cst_NF, biomass_loss_light_cst2_NF,
                                 incident_light) 

X_NF_twice = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, P_m_NF, 2*alpha_NF, I_opt_NF,
                                 biomass_loss_light_temp_NF, biomass_loss_light_light_NF,
                                 biomass_loss_light_cst_NF, biomass_loss_light_cst2_NF,
                                 incident_light) 

print("Prod for 0.5*alpha in % of R2 for calibrated value, no filter:")
print(X_NF_half/X_NF_calib * 100)
print("Prod for 2.0*alpha in % of R2 for calibrated value, no filter:")
print(X_NF_twice/X_NF_calib * 100)

X_F_half = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, P_m_F, 0.5*alpha_F, I_opt_F,
                                 biomass_loss_light_temp_F, biomass_loss_light_light_F,
                                 biomass_loss_light_cst_F, biomass_loss_light_cst2_F,
                                 incident_light) 

X_F_twice = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, P_m_F, 2*alpha_F, I_opt_F,
                                 biomass_loss_light_temp_F, biomass_loss_light_light_F,
                                 biomass_loss_light_cst_F, biomass_loss_light_cst2_F,
                                 incident_light) 

print("Prod for 0.5*alpha in % of R2 for calibrated value, filter:")
print(X_F_half/X_F_calib * 100)
print("Prod for 2.0*alpha in % of R2 for calibrated value, filter:")
print(X_F_twice/X_F_calib * 100)

X_pooled_half = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, P_m_pooled, 0.5*alpha_pooled, I_opt_pooled,
                                 biomass_loss_light_temp_pooled, biomass_loss_light_light_pooled,
                                 biomass_loss_light_cst_pooled, biomass_loss_light_cst2_pooled,
                                 incident_light) 

X_pooled_twice = Biomass_Production_function(dt, nb_hours, initial_biomass_concentration, T_culture,
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, P_m_pooled, 2*alpha_pooled, I_opt_pooled,
                                 biomass_loss_light_temp_pooled, biomass_loss_light_light_pooled,
                                 biomass_loss_light_cst_pooled, biomass_loss_light_cst2_pooled,
                                 incident_light) 

print("Prod for 0.5*alpha in % of R2 for calibrated value, pooled:")
print(X_pooled_half/X_pooled_calib * 100)
print("Prod for 2.0*alpha in % of R2 for calibrated value, pooled:")
print(X_pooled_twice/X_pooled_calib * 100)
