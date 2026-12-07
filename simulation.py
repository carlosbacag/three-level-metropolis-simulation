"""
Author: Carlos Baca Garcia

"""

import numpy as np
import matplotlib.pyplot as plt
import os

# Set random seed for reproducibility
np.random.seed(42)

carpeta_figures = "figures_simulacio" # Create folder where figures are saved
os.makedirs(carpeta_figures, exist_ok=True)

epsilon = 1.0e-21 # Physical constants and parameters
kB = 1.380649e-23
N = 1000 # Number of particles

def temperatura_critica(N, epsilon, kB):
    return 10.0 * epsilon / (kB * np.log(N))

Tc = temperatura_critica(N, epsilon, kB) # Critical temperature

print("=================================================")
print("TEMPERATURA CRÍTICA")
print("=================================================")
print(f"N = {N}")
print(f"Tc = {Tc:.3f} K")

T_baixa = 20 # Representative temperatures for each range
T_ambient = 300
T_intermitja = int(Tc)
T_alta = 20000
temperatures = sorted([T_baixa, T_ambient, T_intermitja, T_alta])

print("\nTemperatures estudiades:")
for T in temperatures:
    if T == T_baixa:
        etiqueta = "Baixa T"
    elif T == T_ambient:
        etiqueta = "Temperatura ambient"
    elif T == T_intermitja:
        etiqueta = "Intermèdia T"
    else:
        etiqueta = "Alta T"
    print(f"{etiqueta:<22} = {T} K")

colors_map = { # Set representative colors for each T
    T_baixa: '#4C72B0',
    T_ambient: '#8172B2',
    T_intermitja: '#DD8452',
    T_alta: '#55A868'
}
colors = [colors_map[T] for T in temperatures]

n_passos = 120000 # Parameters for the Monte Carlo simulation
burn_in = 20000
mostra_cada = 50

energies = np.array([0.0, epsilon, 10.0 * epsilon]) # Possible energies

def inicialitza_estats(N): # Equiprobable initial occupation
    return np.random.choice([0, 1, 2], size=N, p=[1/3, 1/3, 1/3])

def pas_metropolis(estats, beta): # Metropolis step
    i = np.random.randint(len(estats))
    estat_actual = estats[i]

    possibles = [0, 1, 2]
    possibles.remove(estat_actual)
    nou_estat = np.random.choice(possibles)

    delta_E = energies[nou_estat] - energies[estat_actual]

    if delta_E <= 0:
        estats[i] = nou_estat
    else:
        if np.random.rand() < np.exp(-beta * delta_E):
            estats[i] = nou_estat

def mesura_observables(estats): # Measurement of observables
    energia_total = np.sum(energies[estats])
    comptatges = np.bincount(estats, minlength=3)
    probabilitats = comptatges / len(estats)
    return energia_total, probabilitats

def funcio_particio(beta): # Theoretical functions derived
    return (1 + np.exp(-beta * epsilon) + np.exp(-10 * beta * epsilon))

def probabilitats_teoriques(beta):
    Z1 = funcio_particio(beta)
    p1 = 1 / Z1
    p2 = np.exp(-beta * epsilon) / Z1
    p3 = np.exp(-10 * beta * epsilon) / Z1
    return p1, p2, p3

def desviacio_tipica_exacta(N, beta):
    x1 = np.exp(-beta * epsilon)
    x3 = np.exp(-10 * beta * epsilon)
    variancia = (N * epsilon**2 * (x1 + 100*x3 + 81*x1*x3) / (1 + x1 + x3)**2)
    return np.sqrt(variancia)

def desviacio_baixa_T(N, beta):
    return (epsilon * np.sqrt(N) * np.exp(-beta * epsilon / 2))

def desviacio_alta_T(N):
    return epsilon * np.sqrt((182/9) * N)

def rolling_mean(x, window): # Rolling mean calculation to ensure equilibrium
    x = np.asarray(x, dtype=float)
    if window <= 1:
        return x
    if window > len(x):
        window = len(x)

    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")

def simula_sistema(N, T): # System simulation
    beta = 1 / (kB * T)
    estats = inicialitza_estats(N)

    historial_E = []
    historial_p1 = []
    historial_p2 = []
    historial_p3 = []

    for pas in range(n_passos):
        pas_metropolis(estats, beta)

        if pas >= burn_in and pas % mostra_cada == 0:
            E, probs = mesura_observables(estats)
            historial_E.append(E)
            historial_p1.append(probs[0])
            historial_p2.append(probs[1])
            historial_p3.append(probs[2])

    return (np.array(historial_E),
        np.array(historial_p1),
        np.array(historial_p2),
        np.array(historial_p3),
    )

resultats = {} # Simulations for each temperature
for T in temperatures:
    resultats[T] = simula_sistema(N, T)

print("\n=================================================")
print("MITJANES I DISPERSIONS DE p_i")
print("=================================================")
print(f"{'T(K)':>10}{'<p1>±std':>18}{'<p2>±std':>18}{'<p3>±std':>18}")

for T in temperatures: # Calculation of means and standard deviations
    p1_hist = resultats[T][1]
    p2_hist = resultats[T][2]
    p3_hist = resultats[T][3]

    p1_m, p1_s = np.mean(p1_hist), np.std(p1_hist, ddof=1)
    p2_m, p2_s = np.mean(p2_hist), np.std(p2_hist, ddof=1)
    p3_m, p3_s = np.mean(p3_hist), np.std(p3_hist, ddof=1)

    print(
        f"{T:10.2f}"
        f"{(f'{p1_m:.6f}±{p1_s:.6f}'):>18}"
        f"{(f'{p2_m:.6f}±{p2_s:.6f}'):>18}"
        f"{(f'{p3_m:.6f}±{p3_s:.6f}'):>18}"
    )

plt.figure(figsize=(10, 5)) # Plot of the time evolution of energy
for T, color in zip(temperatures, colors):
    historial_E = resultats[T][0]
    temps = np.arange(len(historial_E)) * mostra_cada
    plt.plot(temps, historial_E, color=color, linewidth=1.8, label=f"T = {T} K")

plt.xlabel("Pas de Monte Carlo") # Configure axes and legend
plt.ylabel("Energia total (J)")
plt.grid(True)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "energia_temporal.png"), dpi=300, bbox_inches='tight') # Save plot to folder
plt.show()
plt.close()

T_ref = T_intermitja # Choose critical temperature
E_hist = resultats[T_ref][0]

time_axis = np.arange(len(E_hist)) * mostra_cada # Rolling mean values
win = 50
E_rm = rolling_mean(E_hist, win)
time_rm = time_axis[win-1:]

plt.figure(figsize=(9, 4)) # Rolling mean plot
plt.plot(time_axis, E_hist, alpha=0.35, label="E mostrejada")
plt.plot(time_rm, E_rm, linewidth=2, label="Mitjana mòbil")

plt.xlabel("Pas de Monte Carlo") # Configure axes and legend
plt.ylabel("Energia total (J)")
plt.grid(True)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "mitjana_mobil_energia.png"), dpi=300, bbox_inches='tight') # Save plot to folder
plt.show()
plt.close()

for T in temperatures: # Evolution of populations for each temperature
    beta = 1 / (kB * T)
    historial_p1 = resultats[T][1] # Simulated probability values
    historial_p2 = resultats[T][2]
    historial_p3 = resultats[T][3]

    temps = np.arange(len(historial_p1)) * mostra_cada
    p1_teo, p2_teo, p3_teo = probabilitats_teoriques(beta) # Theoretical values

    plt.figure(figsize=(9, 4.5)) # Plots of the populations of each level
    color_p1 = '#4C72B0'
    color_p2 = '#DD8452'
    color_p3 = '#55A868'
    
    # Simulated populations
    plt.plot(temps, historial_p1, color=color_p1, linewidth=1.8, label='p1 simulada')
    plt.plot(temps, historial_p2, color=color_p2, linewidth=1.8, label='p2 simulada')
    plt.plot(temps, historial_p3, color=color_p3, linewidth=1.8, label='p3 simulada')
    
    # Theoretical populations (dashed line)
    plt.axhline(p1_teo, linestyle='--', linewidth=2, alpha=0.55, color=color_p1, label='p1 teòrica')
    plt.axhline(p2_teo, linestyle='--', linewidth=2, alpha=0.55, color=color_p2, label='p2 teòrica')
    plt.axhline(p3_teo, linestyle='--', linewidth=2, alpha=0.55, color=color_p3, label='p3 teòrica')

    plt.xlabel("Pas de Monte Carlo") # Configure axes and legend
    plt.ylabel("Població relativa")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.02,  1), loc='upper left')
    plt.tight_layout()

    plt.savefig(os.path.join(carpeta_figures, f"poblacions_T_{T}.png"), dpi=300, bbox_inches='tight') # Save plot to folder
    plt.show()
    plt.close()

N_values = np.array([50, 100, 300, 1000]) # Choose several values of N

plt.figure(figsize=(8.5, 5)) # Plot of relative fluctuations
print("\n=================================================")
print("AJUST DE LES FLUCTUACIONS RELATIVES")
print("=================================================")

for T, color in zip(temperatures, colors): # Fluctuations (std(E)/mean(E)) for each temperature
    fluctuacions = []
    for N_test in N_values:
        historial_E, _, _, _ = simula_sistema(N_test, T)
        desviacio = np.std(historial_E, ddof=1) # Square root of the variance of E
        energia_mitjana = np.mean(historial_E) # Expected value of E
        fluctuacions.append(desviacio / energia_mitjana) # Fluctuations of E
    fluctuacions = np.array(fluctuacions)

    x = np.log(N_values) # Linear fit in log-log scale
    y = np.log(fluctuacions)
    pendent, ordenada = np.polyfit(x, y, 1)
    b = pendent
    A = np.exp(ordenada)

    y_fit = ordenada + pendent * x # Calculation of the R^2 coefficient
    SS_res = np.sum((y - y_fit)**2)
    SS_tot = np.sum((y - np.mean(y))**2)
    R2 = 1 - SS_res / SS_tot

    N_fit = np.logspace(np.log10(np.min(N_values)), np.log10(np.max(N_values)), 200) # Fitted line for smooth plotting
    fluctuacions_fit = A * N_fit**b

    diferencia_pendent = b - (-0.5) # Comparison with theoretical value
    error_relatiu_pendent = abs(diferencia_pendent / (-0.5)) * 100

    print(f"\nTemperatura T = {T} K") # Print results
    print("---------------------------------------------")
    print(f"A ajustat                 = {A:.6f}")
    print(f"b ajustat                 = {b:.6f}")
    print(f"R^2                       = {R2:.6f}")
    print(f"b teòric esperat          = {-0.5:.6f}")
    print(f"Diferència b - b_teòric   = {diferencia_pendent:.6f}")
    print(f"Error relatiu en b        = {error_relatiu_pendent:.2f} %")

    plt.loglog(N_values, fluctuacions, 'o', color=color, markersize=6, label=f"T = {T} K") # Simulated points

    plt.loglog(N_fit, fluctuacions_fit, '-', color=color, linewidth=2, alpha=0.8, label=fr"Ajust: $b={b:.3f}$, $R^2={R2:.3f}$") # Fitted line

plt.xlabel("N") # Configure axes and legend
plt.ylabel("std(E) / <E>")
xticks_vals = [50, 100, 200, 300, 500, 700, 1000]
plt.xticks(xticks_vals, labels=[str(x) for x in xticks_vals])
yticks_vals = [0.03, 0.05, 0.1, 0.2, 0.5, 1]
plt.yticks(yticks_vals, labels=[str(y) for y in yticks_vals])
plt.ylim(0.03, 1)
plt.grid(True, which='both')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "fluctuacions_relatives.png"), dpi=300, bbox_inches='tight') # Save plot to folder
plt.show()
plt.close()

# Plot of theoretical probabilities with experimental points
T_values = np.logspace(0, 4.5, 500)
p1_vals = []
p2_vals = []
p3_vals = []

for T in T_values: # Theoretical probabilities for each temperature
    beta = 1 / (kB * T)
    p1, p2, p3 = probabilitats_teoriques(beta)
    p1_vals.append(p1)
    p2_vals.append(p2)
    p3_vals.append(p3)

plt.figure(figsize=(9, 5)) # Plot of theoretical probabilities
color_p1 = '#4C72B0'
color_p2 = '#DD8452'
color_p3 = '#55A868'
plt.semilogx(T_values, p1_vals, color=color_p1, linewidth=2.2, label='p1 teòrica')
plt.semilogx(T_values, p2_vals, color=color_p2, linewidth=2.2, label='p2 teòrica')
plt.semilogx(T_values, p3_vals, color=color_p3, linewidth=2.2, label='p3 teòrica')

for T in temperatures: # Simulated probabilities for each temperature
    historial_p1 = resultats[T][1]
    historial_p2 = resultats[T][2]
    historial_p3 = resultats[T][3]

    # Simulated probability points
    plt.scatter(T, np.mean(historial_p1), color='#1F3B73', edgecolor='black', marker='o', s=45, zorder=5, label='p1 simulada' if T == temperatures[0] else "")
    plt.scatter(T, np.mean(historial_p2), color='#A23E00', edgecolor='black', marker='s', s=45, zorder=5, label='p2 simulada' if T == temperatures[0] else "")
    plt.scatter(T, np.mean(historial_p3), color='#2E6F40', edgecolor='black', marker='^', s=45, zorder=5, label='p3 simulada' if T == temperatures[0] else "")

plt.axvline(Tc, linestyle=':', color='black', linewidth=2, label='Tc') # Critical temperature (vertical line)
plt.xlabel("T (K)") # Configure axes and legend
plt.ylabel("Probabilitat")
plt.grid(True)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "probabilitats_teoria_vs_simulacio.png"), dpi=300, bbox_inches='tight') # Save plot to folder
plt.show()
plt.close()

# Plot of normalized standard deviation
T_values = np.logspace(0, 3.5, 500)
sigma_exacta = []
sigma_low = []
sigma_high = []

for T in T_values: # Deviations (exact, high, and low) for each temperature
    beta = 1 / (kB * T)
    sigma_exacta.append(desviacio_tipica_exacta(N, beta) / (epsilon * np.sqrt(N)))
    sigma_low.append(desviacio_baixa_T(N, beta) / (epsilon * np.sqrt(N)))
    sigma_high.append(desviacio_alta_T(N) / (epsilon * np.sqrt(N)))

plt.figure(figsize=(9, 5)) # Plot of normalized standard deviation
plt.loglog(T_values, sigma_exacta, linewidth=2.5, color='black', label='Exacta')
plt.loglog(T_values, sigma_low, '--', linewidth=2, color='#4C72B0', label='Baixa T')
plt.loglog(T_values, sigma_high, '-.', linewidth=2, color='#C44E52', label='Alta T')

plt.axvline(Tc, linestyle=':', color='gray', linewidth=2, label='Tc') # Critical temperature (vertical line)
plt.xlabel("T (K)") # Configure axes and legend
plt.ylabel(r'$\sigma_E / (\epsilon \sqrt{N})$')
plt.grid(True, which='both')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "sigma_normalitzada_global.png"), dpi=300, bbox_inches='tight') # Save plot to folder
plt.show()
plt.close()

T_zoom = np.logspace(np.log10(20), np.log10(1000), 400) # Restricted temperature range
sigma_exacta_zoom = []
sigma_low_zoom = []
sigma_high_zoom = []

for T in T_zoom: # Deviations (exact, high, and low) for each restricted temperature
    beta = 1 / (kB * T)
    sigma_exacta_zoom.append(desviacio_tipica_exacta(N, beta) / (epsilon * np.sqrt(N)))
    sigma_low_zoom.append(desviacio_baixa_T(N, beta) / (epsilon * np.sqrt(N)))
    sigma_high_zoom.append(desviacio_alta_T(N) / (epsilon * np.sqrt(N)))

plt.figure(figsize=(8.5, 5)) # Plot of normalized standard deviation (restricted)
plt.loglog(T_zoom, sigma_exacta_zoom, linewidth=2.5, color='black', label='Exacta')
plt.loglog(T_zoom, sigma_low_zoom, '--', linewidth=2, color='#4C72B0', label='Baixa T')
plt.loglog(T_zoom, sigma_high_zoom, '-.', linewidth=2, color='#C44E52', label='Alta T')

plt.axvline(Tc, linestyle=':', color='gray', linewidth=2, label='Tc') # Critical temperature (vertical line)
plt.xlabel("T (K)") # Configure axes and legend
plt.ylabel(r'$\sigma_E / (\epsilon \sqrt{N})$')
xticks_zoom = [20, 30, 50, 70, 100, 200, 300, 500, 700, 1000]
plt.xticks(xticks_zoom, labels=[str(x) for x in xticks_zoom])
yticks_zoom = [0.1, 0.2, 0.5, 1, 2, 5]
plt.yticks(yticks_zoom, labels=[str(y) for y in yticks_zoom])
plt.ylim(0.1, 5)
plt.grid(True, which='both')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

plt.savefig(os.path.join(carpeta_figures, "sigma_normalitzada_zoom_transicio.png"), dpi=300, bbox_inches='tight') # Save figure to folder
plt.show()
plt.close()