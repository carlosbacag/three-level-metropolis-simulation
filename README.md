# Metropolis Monte Carlo Simulation of a Three-Level Classical System

Statistical mechanics simulation of $N$ independent, distinguishable classical molecules with three non-degenerate energy levels ($\epsilon_1 = 0$, $\epsilon_2 = \epsilon$, and $\epsilon_3 = 10\epsilon$), developed for the **Thermodynamics and Statistical Mechanics** course at Universitat Autònoma de Barcelona (UAB).

**Author:** Carlos Baca García

---

## 1. Theoretical Background

Consider a system of $N$ independent classical molecules with non-degenerate energy levels $\epsilon_1 = 0$, $\epsilon_2 = \epsilon$, and $\epsilon_3 = 10\epsilon$, where $\beta = (k_B T)^{-1}$.

* **Single-molecule & system partition functions:**
  $$Z_1 = \sum_{i=1}^{3} e^{-\beta\epsilon_i} = 1 + e^{-\beta\epsilon} + e^{-10\beta\epsilon}, \qquad Z = Z_1^N$$

* **Equilibrium occupation probabilities:**
  $$p_i = \frac{e^{-\beta\epsilon_i}}{Z_1}, \qquad i \in \{1, 2, 3\}$$

* **Critical population temperature ($T_c$) of the third level:**  
  Imposing $\langle N_3 \rangle = N p_3 \sim 1$ in the low-temperature regime yields the threshold above which the highest energy level becomes appreciably populated:
  $$T_c \simeq \frac{10\epsilon}{k_B \log N}.$$
  For the simulation parameters $N = 1000$ and $\epsilon = 1.0 \times 10^{-21}\text{ J}$ ($\epsilon/k_B \approx 72.4\text{ K}$), this gives **$T_c \approx 104.853\text{ K}$**.

* **Internal energy, heat capacity, and energy fluctuations:**
  $$U = N\epsilon \frac{e^{-\beta\epsilon} + 10e^{-10\beta\epsilon}}{1 + e^{-\beta\epsilon} + e^{-10\beta\epsilon}}, \qquad \sigma_E^2 = k_B T^2 C_V = N\epsilon^2 \frac{e^{-\beta\epsilon} + 100e^{-10\beta\epsilon} + 81e^{-11\beta\epsilon}}{(1 + e^{-\beta\epsilon} + e^{-10\beta\epsilon})^2}$$
  * **Low-temperature limit ($k_B T \ll \epsilon$):** $C_V \sim T^{-2} e^{-\beta\epsilon}$ and $\sigma_E / (\epsilon\sqrt{N}) \approx e^{-\beta\epsilon/2}$ (fluctuations are exponentially suppressed).
  * **High-temperature limit ($k_B T \gg 10\epsilon$):** $p_i \to 1/3$, $C_V \sim \frac{182}{9}\frac{N\epsilon^2}{k_B T^2} \propto T^{-2}$, and $\sigma_E / (\epsilon\sqrt{N}) \to \sqrt{182/9} \approx 4.50$.

---

## 2. Simulation Methodology & Parameters

The script `simulation.py` samples equilibrium configurations using the **Metropolis algorithm** (`np.random.seed(42)`):

1. **Initialization:** Each of the $N$ molecules is randomly assigned to state $\{0, 1, 2\}$ with uniform probability ($1/3$).
2. **Metropolis Step:** At each elementary step, one particle is chosen at random and proposed a symmetric transition to one of the other two energy states. The move is accepted with probability $A(\Delta E) = \min\{1, e^{-\beta\Delta E}\}$.
3. **Thermalization & Sampling:**
   * Total elementary steps: `n_passos = 120000`
   * Burn-in discarded: `burn_in = 20000` (~20 Monte Carlo sweeps per particle for $N = 1000$)
   * Sampling interval: `mostra_cada = 50` steps (~2,000 decorrelated samples per temperature)
4. **Temperatures Studied:** $T = 20\text{ K}$ (low $T$), $T = 104\text{ K}$ ($\approx T_c$), $T = 300\text{ K}$ (room $T$), and $T = 20000\text{ K}$ (high $T$).

---

## 3. Main Results

### Equilibrium Verification
Stationarity after the burn-in period is verified by tracking the total energy time series $E(t)$ and a rolling average (window of 50 samples, i.e., 2,500 elementary steps) at $T = 104\text{ K}$:

| Total Energy Evolution $E(t)$ | Rolling Mean Diagnostic ($T = 104\text{ K}$) |
| :---: | :---: |
| ![Total Energy](figures_simulacio/energia_temporal.png) | ![Rolling Mean](figures_simulacio/mitjana_mobil_energia.png) |

### Level Occupations vs. Temperature ($N = 1000$)
Simulated relative populations $\langle p_i \rangle_{\text{MC}}$ agree with exact Boltzmann predictions across all four temperature regimes:

| $T\text{ (K)}$ | $\langle p_1 \rangle_{\text{MC}} \pm \sigma$ (Theory) | $\langle p_2 \rangle_{\text{MC}} \pm \sigma$ (Theory) | $\langle p_3 \rangle_{\text{MC}} \pm \sigma$ (Theory) |
| :---: | :---: | :---: | :---: |
| **20** | $0.9731 \pm 0.0044$ ($0.9740$) | $0.0269 \pm 0.0044$ ($0.0260$) | $0.00 \pm 0.00$ ($0.0000$) |
| **104** | $0.667 \pm 0.016$ ($0.6670$) | $0.332 \pm 0.016$ ($0.3324$) | $0.00062 \pm 0.00082$ ($0.00063$) |
| **300** | $0.535 \pm 0.015$ ($0.5334$) | $0.419 \pm 0.016$ ($0.4190$) | $0.0463 \pm 0.0068$ ($0.0477$) |
| **20000** | $0.337 \pm 0.015$ ($0.3377$) | $0.338 \pm 0.016$ ($0.3365$) | $0.325 \pm 0.015$ ($0.3257$) |

![Theoretical vs Simulated Probabilities](figures_simulacio/probabilitats_teoria_vs_simulacio.png)

### Finite-Size Scaling of Energy Fluctuations
Repeating the simulation for $N \in \{50, 100, 300, 1000\}$ confirms the thermodynamic scaling law $\sigma_E / \langle E \rangle = A N^b$ with theoretical slope $b = -0.5$:

* **$T = 20\text{ K}$:** $b = -0.508$ ($R^2 = 0.999$)
* **$T = 104\text{ K}$:** $b = -0.528$ ($R^2 = 1.000$)
* **$T = 300\text{ K}$:** $b = -0.493$ ($R^2 = 1.000$)
* **$T = 20000\text{ K}$:** $b = -0.508$ ($R^2 = 0.996$)

| Relative Fluctuations Scaling ($\sigma_E / \langle E \rangle$) | Normalized Fluctuations Transition ($\sigma_E / \epsilon\sqrt{N}$) |
| :---: | :---: |
| ![Relative Fluctuations](figures_simulacio/fluctuacions_relatives.png) | ![Normalized Sigma Zoom](figures_simulacio/sigma_normalitzada_zoom_transicio.png) |

   The script prints the critical temperature, equilibrium averages, and log-log regression fits to the console, and saves all 10 plots inside `figures_simulacio/`.
