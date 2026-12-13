# ============================================================
# Introduction
# ============================================================
# This code compares the experimental results obtained in a Cultivation System 
# HDC 6.10B from CellDeg GmbH (Berlin, Germany)  with the results of the 
# simulations of the growth model.
# Two types of cultures were done : short (4h) and long (6 days)
# 8 short tests and 2 long tests were performed in three cuvettes for each condition
# ============================================================

import numpy as np

import matplotlib.pyplot as plt


# ============================================================
# Read Experimental Data from csv files
# ============================================================

data_NF = np.genfromtxt('data_section3.4_NF.csv', delimiter=';')
data_F = np.genfromtxt('data_section3.4_F.csv', delimiter=';')

# Columns are: 0 = duration (h), 1 = Incident Light Intensity (µmol/m2/s), 
# 2 = initial biomass concentration (g/L), 3 = experimental final biomass 
# concentration (g/L), 4 = uncertainty on the final biomass concentration (g/L),
# 5 = uncertainty on the Incident Light Intensity (µmol/m2/s)

# ============================================================
# Fixed simulation settings
# ============================================================
dt = 100              # s, simulation time step
culture_depth = 0.038  # m, depth of the culture in the cuvette

T_labo = 22  # °C temperature of the lab
lid_transparency = 0.74 # 74% of the light goes through the lid
# ============================================================
# Growth model parameters - With the Filter (F) and with No Filter (NF) conditions
# ============================================================

# --- Temperature dependency ---
T_min_NF, T_opt_NF, T_max_NF = 0.0, 31.8, 45.7  # °C
T_min_F,  T_opt_F,  T_max_F  = 0.0, 28.7, 42.6  # °C
T_min_pooled,  T_opt_pooled,  T_max_pooled  = 0.0, 29.6, 45.3  # °C

# --- Light dependency ---
I_opt_NF, P_m_NF, alpha_NF = 213, 0.0968, 0.0068751  # µmol/m2/s, g/g/h, h/g/g
I_opt_F,  P_m_F,  alpha_F  = 334, 0.112, 0.00369
I_opt_pooled,  P_m_pooled,  alpha_pooled  = 279, 0.100, 0.00438

# alpha_NF, alpha_F, alpha_pooled = 0.00104426, 0.00154954, 0.00079415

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

# --- Coefficient Correlation Function ---

def r_squared(data, total):
    data_moy = np.average(data)
    residue = np.sum((data - total) ** 2)
    sum_squares = np.sum((data - data_moy) ** 2)
    return 1 - residue / sum_squares

# --- Function that estimates the temperature of the culture using the incident light (after the lid)
# and the presence of a filter  ---

def Culture_Temp(T_labo, Light_AfterLid, filter_boolean):
    if filter_boolean == True: return T_labo + Light_AfterLid * 0.0238
    if filter_boolean == False: return T_labo + Light_AfterLid * 0.0074
    
# ============================================================
# Final Biomass Concentrations simulated by the model
# ============================================================

# --- No Filter ---

Light_AfterLid_NF = 0.74 * data_NF[:,1]
T_culture_NF = Culture_Temp(T_labo, Light_AfterLid_NF, False)

Final_Biomass_Concentration_NF = np.array([
    Biomass_Production_function(dt, data_NF[k,0],  
                                data_NF[k,2], T_culture_NF[k],
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, 
                                 P_m_NF, alpha_NF, I_opt_NF, biomass_loss_light_temp_NF, 
                                 biomass_loss_light_light_NF, biomass_loss_light_cst_NF, 
                                 biomass_loss_light_cst2_NF, Light_AfterLid_NF[k])
    for k in range(len(data_NF[:,0]))
    ])

# --- Filter ---
Light_AfterLid_F = 0.74 * data_F[:,1]
T_culture_F = Culture_Temp(T_labo, Light_AfterLid_F, False)

Final_Biomass_Concentration_F = np.array([
    Biomass_Production_function(dt, data_F[k,0],  
                                data_F[k,2], T_culture_F[k],
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, 
                                 P_m_F, alpha_F, I_opt_F, biomass_loss_light_temp_F, 
                                 biomass_loss_light_light_F, biomass_loss_light_cst_F, 
                                 biomass_loss_light_cst2_F, Light_AfterLid_F[k])
    for k in range(len(data_F[:,0]))
    ])

#--- pooled ---

data_pooled = np.concatenate((data_NF,data_F))

Light_AfterLid_pooled = 0.74 * data_pooled[:,1]
T_culture_pooled = Culture_Temp(T_labo, Light_AfterLid_pooled, False)

Final_Biomass_Concentration_pooled = np.array([
    Biomass_Production_function(dt, data_pooled[k,0],  
                                data_pooled[k,2], T_culture_pooled[k],
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, 
                                 P_m_pooled, alpha_pooled, I_opt_pooled, biomass_loss_light_temp_pooled, 
                                 biomass_loss_light_light_pooled, biomass_loss_light_cst_pooled, 
                                 biomass_loss_light_cst2_pooled, Light_AfterLid_pooled[k])
    for k in range(len(data_pooled[:,0]))
    ])

# ============================================================
# Plots
# ============================================================

# --- No Filter ---

# --- Variance of the prediction (based on residuals) ---
residuals_NF = Final_Biomass_Concentration_NF - data_NF[:,3]
pred_variance_NF = np.var(residuals_NF)
pred_std_NF = np.sqrt(pred_variance_NF)

Final_Biomass_Concentration_NF_std = pred_std_NF * np.ones_like(Final_Biomass_Concentration_NF)


fig, ax = plt.subplots(figsize=(6, 6))
ax.errorbar(data_NF[0:9, 3], Final_Biomass_Concentration_NF[0:9], xerr=data_NF[0:9, 4],
            yerr=Final_Biomass_Concentration_NF_std[0:9], fmt='o', color="darkblue", 
            mec = 'black', ecolor='gray', ms = 8,
            elinewidth=1, capsize=3)
ax.errorbar(data_NF[9:33, 3], Final_Biomass_Concentration_NF[9:33], xerr=data_NF[9:33, 4],
            yerr=Final_Biomass_Concentration_NF_std[9:33], fmt='o', color="lightblue", mec = 'black',ecolor='gray', 
            ms = 8, elinewidth=1, capsize=3)
ax.legend(['Long tests', 'Short tests'], loc = 'lower right')

lims = [np.min([ax.get_xlim(), ax.get_ylim()]), np.max([ax.get_xlim(), ax.get_ylim()])]
ax.plot(lims, lims, 'k--', linewidth=1)
diff = lims[1] - lims[0]

ax.text(0.1*diff+lims[0],0.9*lims[1],"A", fontsize = 20, fontweight = 'bold')
ax.text(0.1*diff+lims[0],0.8*lims[1],"No Filter", fontsize = 20, fontweight = 'bold')
ax.tick_params(axis='both', which='major', labelsize=16)


ax.set_aspect('equal')
ax.set_xlim(lims)
ax.set_ylim(lims)
# graph_text = (r'$R^2 = $' + str(round(r_squared(data_NF[:, 3], Final_Biomass_Concentration_NF), 4))
#               + '\n' + r'$\sigma^2_{pred} = $' + str(round(pred_variance_NF, 4)))
# ax.text(0.5, 2.0, graph_text, fontsize=15)
plt.xlabel(r"Measured biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)
plt.ylabel(r"Simulated biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)

plt.show()

# --- Filter ---

# --- Variance of the prediction (based on residuals) ---
residuals_F = Final_Biomass_Concentration_F - data_F[:,3]
pred_variance_F = np.var(residuals_F)
pred_std_F = np.sqrt(pred_variance_F)

Final_Biomass_Concentration_F_std = pred_std_F * np.ones_like(Final_Biomass_Concentration_F)


fig, ax = plt.subplots(figsize=(6, 6))
ax.errorbar(data_F[0:9, 3], Final_Biomass_Concentration_F[0:9], xerr=data_F[0:9, 4],
            yerr=Final_Biomass_Concentration_F_std[0:9], fmt='o', color="darkred", 
            mec = 'black', ecolor='gray', ms = 8,
            elinewidth=1, capsize=3)
ax.errorbar(data_F[9:33, 3], Final_Biomass_Concentration_F[9:33], xerr=data_F[9:33, 4],
            yerr=Final_Biomass_Concentration_F_std[9:33], fmt='o', color="red", mec = 'black',ecolor='gray', 
            ms = 8, elinewidth=1, capsize=3)
ax.legend(['Long tests', 'Short tests'], loc = 'lower right')

lims = [np.min([ax.get_xlim(), ax.get_ylim()]), np.max([ax.get_xlim(), ax.get_ylim()])]
ax.plot(lims, lims, 'k--', linewidth=1)
diff = lims[1] - lims[0]

ax.text(0.1*diff+lims[0],0.9*lims[1],"B", fontsize = 20, fontweight = 'bold')
ax.text(0.1*diff+lims[0],0.8*lims[1],"Filter", fontsize = 20, fontweight = 'bold')
ax.tick_params(axis='both', which='major', labelsize=16)


ax.set_aspect('equal')
ax.set_xlim(lims)
ax.set_ylim(lims)
# graph_text = (r'$R^2 = $' + str(round(r_squared(data_F[:, 3], Final_Biomass_Concentration_F), 4))
#               + '\n' + r'$\sigma^2_{pred} = $' + str(round(pred_variance_F, 4)))
# ax.text(0.5, 2.0, graph_text, fontsize=15)
plt.xlabel(r"Measured biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)
plt.ylabel(r"Simulated biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)

plt.show()


# --- All data pooled ---

# --- Variance of the prediction (based on residuals) ---
residuals_pooled = Final_Biomass_Concentration_pooled - data_pooled[:,3]
pred_variance_pooled = np.var(residuals_pooled)
pred_std_pooled = np.sqrt(pred_variance_pooled)

Final_Biomass_Concentration_pooled_std = pred_std_pooled * np.ones_like(Final_Biomass_Concentration_pooled)


fig, ax = plt.subplots(figsize=(6, 6))
ax.errorbar(data_pooled[0:9, 3], Final_Biomass_Concentration_pooled[0:9], xerr=data_pooled[0:9, 4],
            yerr=Final_Biomass_Concentration_pooled_std[0:9], fmt='o', color="black", 
            mec = 'black', ecolor='gray', ms = 8,
            elinewidth=1, capsize=3)
ax.errorbar(data_pooled[9:33, 3], Final_Biomass_Concentration_pooled[9:33], xerr=data_pooled[9:33, 4],
            yerr=Final_Biomass_Concentration_pooled_std[9:33], fmt='o', color="grey", mec = 'black',ecolor='gray', 
            ms = 8, elinewidth=1, capsize=3)
ax.errorbar(data_pooled[33:42, 3], Final_Biomass_Concentration_pooled[33:42], xerr=data_pooled[33:42, 4],
            yerr=Final_Biomass_Concentration_pooled_std[33:42], fmt='o', color="black", 
            mec = 'black', ecolor='gray', ms = 8,
            elinewidth=1, capsize=3)
ax.errorbar(data_pooled[42:, 3], Final_Biomass_Concentration_pooled[42:], xerr=data_pooled[42:, 4],
            yerr=Final_Biomass_Concentration_pooled_std[42:], fmt='o', color="grey", mec = 'black',ecolor='gray', 
            ms = 8, elinewidth=1, capsize=3)



ax.legend(['Long tests', 'Short tests'], loc = 'lower right')

lims = [np.min([ax.get_xlim(), ax.get_ylim()]), np.max([ax.get_xlim(), ax.get_ylim()])]
ax.plot(lims, lims, 'k--', linewidth=1)
diff = lims[1] - lims[0]

ax.text(0.1*diff+lims[0],0.9*lims[1],"C", fontsize = 20, fontweight = 'bold')
ax.text(0.1*diff+lims[0],0.8*lims[1],"Pooled Data", fontsize = 20, fontweight = 'bold')
ax.tick_params(axis='both', which='major', labelsize=16)


ax.set_aspect('equal')
ax.set_xlim(lims)
ax.set_ylim(lims)
# graph_text = (r'$R^2 = $' + str(round(r_squared(data_pooled[:, 3], Final_Biomass_Concentration_pooled), 4))
#               + '\n' + r'$\sigma^2_{pred} = $' + str(round(pred_variance_pooled, 4)))
# ax.text(0.5, 2.0, graph_text, fontsize=15)
plt.xlabel(r"Measured biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)
plt.ylabel(r"Simulated biomass (g·L$\mathregular{^{-1}}$)", fontsize = 16)

plt.show()

# ============================================================
# Correlation Coefficients
# ============================================================

r2_NF = r_squared(data_NF[:,3], Final_Biomass_Concentration_NF)
r2_F = r_squared(data_F[:,3], Final_Biomass_Concentration_F)
r2_pooled = r_squared(data_pooled[:,3], Final_Biomass_Concentration_pooled)
print('R2 for No filter =', r2_NF)
print('R2 for filter =', r2_F)
print('R2 for pooled data =', r2_pooled)

# ============================================================
# Productivities
# ============================================================

prod_simu_NF = (Final_Biomass_Concentration_NF - data_NF[:,2]) / data_NF[:,0]
prod_measure_NF = (data_NF[:,3] - data_NF[:,2]) / data_NF[:,0]

prod_simu_F = (Final_Biomass_Concentration_F - data_F[:,2]) / data_F[:,0]
prod_measure_F = (data_F[:,3] - data_F[:,2]) / data_F[:,0]


prod_simu_pooled = (Final_Biomass_Concentration_pooled - data_pooled[:,2]) / data_pooled[:,0]
prod_measure_pooled = (data_pooled[:,3] - data_pooled[:,2]) / data_pooled[:,0]




print('prod R2 for No filter =', r_squared(prod_measure_NF, prod_simu_NF))
print('prod R2 for filter =', r_squared(prod_measure_F, prod_simu_F))
print('prod R2 for Pooled data =', r_squared(prod_measure_pooled, prod_simu_pooled))

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(prod_measure_pooled, prod_simu_pooled, color='black', )

lims = [np.min([ax.get_xlim(), ax.get_ylim()]), np.max([ax.get_xlim(), ax.get_ylim()])]
ax.plot(lims, lims, 'k--', linewidth=1)
diff = lims[1] - lims[0]

ax.text(0.1*diff+lims[0],0.9*lims[1],"C", fontsize = 20, fontweight = 'bold')
ax.text(0.1*diff+lims[0],0.8*lims[1],"Pooled Data", fontsize = 20, fontweight = 'bold')
ax.tick_params(axis='both', which='major', labelsize=16)

ax.set_aspect('equal')
ax.set_xlim(lims)
ax.set_ylim(lims)

plt.xlabel(r"Measured biomass productivity (g·L$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)", fontsize = 16)
plt.ylabel(r"Simulated biomass productivity (g·L$\mathregular{^{-1}}$·h$\mathregular{^{-1}}$)", fontsize = 16)

plt.show()

# ============================================================
# Optimize alpha
# ============================================================

from scipy.optimize import minimize

def residual_alpha_NF(alpha):
    prediction = np.array([
        Biomass_Production_function(dt, data_NF[k,0],  
                                    data_NF[k,2], T_culture_NF[k],
                                     culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, 
                                     P_m_NF, alpha, I_opt_NF, biomass_loss_light_temp_NF, 
                                     biomass_loss_light_light_NF, biomass_loss_light_cst_NF, 
                                     biomass_loss_light_cst2_NF, Light_AfterLid_NF[k])
        for k in range(len(data_NF[:,0]))
        ])
    return np.sum((prediction-data_NF[:,3])**2)


bounds =[(0,0.01)]
res_NF = minimize(residual_alpha_NF, alpha_NF, bounds = bounds, method='L-BFGS-B')
prediction_NF = np.array([
    Biomass_Production_function(dt, data_NF[k,0],  
                                data_NF[k,2], T_culture_NF[k],
                                 culture_depth, Ea_NF, T_min_NF, T_opt_NF, T_max_NF, 
                                 P_m_NF, res_NF.x, I_opt_NF, biomass_loss_light_temp_NF, 
                                 biomass_loss_light_light_NF, biomass_loss_light_cst_NF, 
                                 biomass_loss_light_cst2_NF, Light_AfterLid_NF[k])
    for k in range(len(data_NF[:,0]))
    ])
print("NF:")
print(f"Alpha NF = {alpha_NF}")
print(f"After optimization = {res_NF.x}")
print(f"R2 NF = {r2_NF}")
print(f"After optimization = {r_squared(data_NF[:,3], prediction_NF)}")




def residual_alpha_F(alpha):
    prediction = np.array([
        Biomass_Production_function(dt, data_F[k,0],  
                                    data_F[k,2], T_culture_F[k],
                                     culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, 
                                     P_m_F, alpha, I_opt_F, biomass_loss_light_temp_F, 
                                     biomass_loss_light_light_F, biomass_loss_light_cst_F, 
                                     biomass_loss_light_cst2_F, Light_AfterLid_F[k])
        for k in range(len(data_F[:,0]))
        ])
    return np.sum((prediction-data_F[:,3])**2)


bounds =[(0,0.01)]
res_F = minimize(residual_alpha_F, alpha_F, bounds = bounds, method='L-BFGS-B')
prediction_F = np.array([
    Biomass_Production_function(dt, data_F[k,0],  
                                data_F[k,2], T_culture_F[k],
                                 culture_depth, Ea_F, T_min_F, T_opt_F, T_max_F, 
                                 P_m_F, res_F.x, I_opt_F, biomass_loss_light_temp_F, 
                                 biomass_loss_light_light_F, biomass_loss_light_cst_F, 
                                 biomass_loss_light_cst2_F, Light_AfterLid_F[k])
    for k in range(len(data_F[:,0]))
    ])
print("F:")
print(f"Alpha F = {alpha_F}")
print(f"After optimization = {res_F.x}")
print(f"R2 F = {r2_F}")
print(f"After optimization = {r_squared(data_F[:,3], prediction_F)}")

def residual_alpha_pooled(alpha):
    prediction = np.array([
        Biomass_Production_function(dt, data_pooled[k,0],  
                                    data_pooled[k,2], T_culture_pooled[k],
                                     culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, 
                                     P_m_pooled, alpha, I_opt_pooled, biomass_loss_light_temp_pooled, 
                                     biomass_loss_light_light_pooled, biomass_loss_light_cst_pooled, 
                                     biomass_loss_light_cst2_pooled, Light_AfterLid_pooled[k])
        for k in range(len(data_pooled[:,0]))
        ])
    return np.sum((prediction-data_pooled[:,3])**2)


bounds =[(0,0.01)]
res_pooled = minimize(residual_alpha_pooled, alpha_pooled, bounds = bounds, method='L-BFGS-B')
prediction_pooled = np.array([
    Biomass_Production_function(dt, data_pooled[k,0],  
                                data_pooled[k,2], T_culture_pooled[k],
                                 culture_depth, Ea_pooled, T_min_pooled, T_opt_pooled, T_max_pooled, 
                                 P_m_pooled, res_pooled.x, I_opt_pooled, biomass_loss_light_temp_pooled, 
                                 biomass_loss_light_light_pooled, biomass_loss_light_cst_pooled, 
                                 biomass_loss_light_cst2_pooled, Light_AfterLid_pooled[k])
    for k in range(len(data_pooled[:,0]))
    ])


print("Pooled:")
print(f"Alpha pooled = {alpha_pooled}")
print(f"After optimization = {res_pooled.x}")
print(f"R2 pooled = {r2_pooled}")
print(f"After optimization = {r_squared(data_pooled[:,3], prediction_pooled)}")
