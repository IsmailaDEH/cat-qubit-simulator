<div align="center">

# 🐈 catqubit : moteur de simulation de qubits de chat bosoniques

**Équation de Lindblad · trajectoires quantiques Monte-Carlo · fonction de Wigner exacte · porte Z sur un chat de Kerr · protection exponentielle contre les bit-flips**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![tests](https://github.com/IsmailaDEH/cat-qubit-simulator/actions/workflows/tests.yml/badge.svg)

</div>

Un qubit de chat encode l'information dans deux états cohérents |±α⟩ d'un oscillateur (une cavité micro-onde). Plus α est grand, plus les **bit-flips** sont rares ; seuls les **phase-flips** restent à corriger. C'est l'architecture développée notamment par Alice & Bob.

`catqubit` est un moteur de simulation reproductible de cet oscillateur ouvert. On peut l'utiliser de trois façons :
- comme **bibliothèque Python typée** ;
- en **ligne de commande** (`catqubit run config.yaml`) ;
- avec une **application Streamlit**.

Chaque solveur est validé contre une solution analytique ou une référence exacte.

<p align="center"><img src="figures/01_wigner_chats.png" width="95%" alt="Fonctions de Wigner des chats pair et impair"></p>

## Sommaire

1. [Installation](#installation)
2. [Démarrage rapide](#démarrage-rapide)
3. [Modèle physique](#modèle-physique)
4. [Solveurs](#solveurs)
5. [Ligne de commande](#ligne-de-commande)
6. [Configuration](#configuration)
7. [Sorties et interprétation](#sorties-et-interprétation)
8. [Utilisation comme bibliothèque](#utilisation-comme-bibliothèque)
9. [Validation et tests](#validation-et-tests)
10. [Performances](#performances)
11. [Note technique (LaTeX / PDF)](#note-technique-latex--pdf)
12. [Structure du projet](#structure-du-projet)

## Installation

Python ≥ 3.11 (testé en 3.12 et 3.13).

```bash
git clone https://github.com/IsmailaDEH/cat-qubit-simulator.git
cd cat-qubit-simulator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"        # moteur + outils de test + application Streamlit
catqubit --version
```

`pip install -e .` installe le moteur seul (NumPy, SciPy, Matplotlib, pydantic, PyYAML, click, pandas, pyarrow, h5py).

## Démarrage rapide

```bash
# 1. Vérifier une configuration (aucun calcul ; affiche la version résolue)
catqubit validate configs/chat_dissipatif_bitflip.yaml

# 2. Lancer la simulation : le chemin du run est affiché sur stdout
catqubit run configs/chat_dissipatif_bitflip.yaml
#   → runs/chat_dissipatif_bitflip-20261206-115233-657a3bd5

# 3. Lire la synthèse
catqubit show runs/chat_dissipatif_bitflip-*
```

```
Taux :
  Gamma_X_spectral             0.00235067
  Gamma_X_fit                  0.00235067
  Gamma_X_fit_over_spectral    1
```

Le taux de bit-flip est ajusté sur la décroissance de ⟨Z_L⟩(t) et comparé à la plus petite valeur propre du liouvillien : les deux coïncident.

```bash
# 4. Balayage paramétrique : un run par point + tableau sweep.parquet + figure
catqubit sweep configs/chat_dissipatif_bitflip.yaml -p system.alpha=0.8:1.6:5

# 5. Toutes les figures du README et resultats.json (~25 s)
python analyse.py

# 6. Application interactive
streamlit run app.py
```

## Modèle physique

Les équations complètes, les hypothèses, les unités et les domaines de validité sont dans **[docs/modele.md](docs/modele.md)**. Le résumé ci-dessous en reprend l'essentiel.

**Unités.** ħ = 1, toutes les grandeurs sont sans dimension. Les taux sont exprimés dans une unité de référence (κ₂ pour le chat dissipatif, K pour le chat de Kerr), et les temps dans l'unité inverse.

**Hamiltonien.** Dans le référentiel tournant :

H = −K a†²a² + Kα²(a†² + a²) + ε_Z(a + a†)

**Dissipation (équation de Lindblad).** dρ/dt = −i[H, ρ] + Σ_k D[L_k]ρ, avec les canaux suivants :

| Canal | Opérateur | Rôle |
|---|---|---|
| Deux photons | L₂ = √κ₂ (a² − α²) | stabilise les états \|±α⟩ |
| Perte d'un photon | L₁ = √(κ₁(1 + n_th)) a | phase-flips |
| Gain thermique | L₊ = √(κ₁ n_th) a† | bain à température finie |
| Déphasage | L_φ = √κ_φ a†a | active les bit-flips |

**Qubit logique.** On note |C±⟩ ∝ |α⟩ ± |−α⟩ les chats (parité ±1). La base logique est |0_L⟩, |1_L⟩ = (|C+⟩ ± |C−⟩)/√2 ≈ |±α⟩. Les observables suivies sont ⟨n⟩, la parité ⟨Π⟩, ⟨Z_L⟩, ⟨X_L⟩ et la pureté.

**Espace de Fock tronqué.** Avec `N: auto`, la troncature N est choisie pour que le poids perdu par |α⟩ soit inférieur à `truncation_tol`. Pendant l'évolution, la population des 2 derniers niveaux est contrôlée à chaque instant de sortie : un dépassement arrête le calcul avec le code de sortie 3.

## Solveurs

| `solver.method` | Méthode | Erreur | Coût | Domaine |
|---|---|---|---|---|
| `exact` | e^{ℒΔt} dense (référence) | arrondi (~10⁻¹⁴) | O(N⁶), mémoire O(N⁴) | N ≲ 40 |
| `sparse` | ℒ creux + `expm_multiply` (Al-Mohy–Higham) | ~10⁻¹³ contre `exact` | ≈ O(N³) mesuré, mémoire O(N²) | N ≲ 120 |
| `rk4` | Runge–Kutta 4 à pas fixe, sur la forme matricielle | pas calibré pour une erreur cible (défaut 10⁻⁹) | pas ∝ 1/(κ₂N²) : peu adapté aux problèmes raides | problèmes non raides |
| `mcwf` | trajectoires quantiques (temps d'attente, Brent) | statistique, en 1/√M (erreur type fournie) | O(N²) par pas et par trajectoire, `n_jobs` processus | grands N, statistiques de sauts |

Le **spectre** du liouvillien par secteur de parité donne Γ_X (bit-flip) et Γ_Z (phase-flip). Il est calculé par itération inverse décalée sur le liouvillien creux (§10.2), contre `dense` pour la diagonalisation complète. Pour Γ_X ≲ 10⁻⁹, seule la méthode creuse est précise : la méthode dense se trompe de 0,18 % à |α|² = 6.

## Ligne de commande

```
catqubit [-v|-vv|-q] COMMANDE …
```

| Commande | Rôle |
|---|---|
| `validate CONFIG [--set k=v]` | Valide la configuration, contrôle la troncature et le budget mémoire, affiche la configuration résolue (YAML). |
| `run CONFIG [-o DIR] [--runs-dir runs] [--seed S] [--set k=v …] [--force] [--no-plots]` | Lance une simulation et écrit un dossier de run. |
| `sweep CONFIG -p cle=debut:fin:nombre [-p cle=v1,v2 …] [-o DIR]` | Balayage sur le produit cartésien des paramètres. Tous les points sont validés avant le premier calcul. |
| `show RUN [--json]` | Synthèse d'un run, ou tableau d'un balayage. |
| `list [ROOT]` | Liste les runs complets. |
| `plot RUN` | (Re)génère les figures d'un run ou d'un balayage. |
| `bench [--quick] [--profile METHODE] [-o DIR]` | Mesure le temps, la mémoire et le scaling en N, et l'accélération du Monte-Carlo parallèle. |

**Exemples**

```bash
catqubit run configs/porte_z_kerr.yaml --set system.alpha=2.5 --set system.eps_z=0.31416
catqubit run configs/trajectoires_chat.toml --seed 7 --set solver.n_jobs=4 -o runs/traj-s7
catqubit sweep configs/chat_dissipatif_parite.yaml -p system.kappa1=0.005,0.01,0.02 -p system.alpha=1:2:3
catqubit -v run configs/oscillateur_amorti.yaml      # messages de progression sur stderr
```

**Codes de sortie**

| Code | Signification |
|---|---|
| 0 | Succès. |
| 1 | Erreur interne inattendue (la trace complète s'affiche avec `-vv`). |
| 2 | Entrée invalide : configuration, option, fichier absent, dossier de sortie existant (sans `--force`), budget mémoire dépassé. |
| 3 | Échec numérique : troncature insuffisante, instabilité, perte de trace ou de positivité. |
| 130 | Interruption (Ctrl-C). Aucun dossier partiel n'est laissé. |

**Garde-fous**
- Un run est écrit dans un dossier temporaire, puis renommé : un run interrompu ou en échec ne laisse jamais de résultat partiel.
- `--force` ne remplace qu'un dossier créé par catqubit, reconnu à son `metadata.json`. Un dossier étranger n'est jamais supprimé.
- Aucun appel à un service externe. La seule commande système lancée est `git rev-parse`, en lecture seule, pour les métadonnées.

## Configuration

Les formats acceptés sont YAML, JSON et TOML. Toute clé inconnue est refusée (une faute de frappe est donc signalée), et chaque erreur est localisée, par exemple `system.kappa1 : Input should be greater than or equal to 0`. La configuration résolue, avec toutes les valeurs par défaut explicites, est archivée dans chaque run.

```yaml
name: chat_dissipatif_bitflip   # préfixe du dossier de run
seed: 0                          # graine maître (mcwf) ; --seed la remplace
system:
  N: auto            # ou un entier ≥ 2
  alpha: 1.2
  K: 0.0             # Kerr (chat de Kerr si > 0)
  kappa2: 1.0        # dissipation à deux photons
  kappa1: 0.05       # perte d'un photon
  kappa_phi: 0.01    # déphasage
  n_th: 0.0          # occupation thermique
  eps_z: 0.0         # commande de porte Z
  truncation_tol: 1.0e-8
  margin: 8
initial_state:
  kind: logical_0    # vacuum | fock (n) | coherent (amplitude: [re, im]) | cat_plus | cat_minus
                     # | logical_0 | logical_1 | thermal (nbar)
time: {t_final: 60.0, n_points: 121}
solver:
  method: exact      # exact | sparse | rk4 | mcwf
  dt: null           # rk4 : pas maximal (null : stable puis calibré)
  target_error: 1.0e-9
  n_traj: 500        # mcwf
  n_jobs: 1          # mcwf : processus (résultat identique bit à bit)
  max_memory_gb: 2.0 # refuse un calcul dont la mémoire estimée dépasse ce budget
tolerances: {invariant: 1.0e-8, tail: 1.0e-6}
output:
  timeseries_format: parquet   # ou csv
  store_states: false          # ρ(t) en HDF5 (exact, sparse, rk4)
  store_samples: false         # observables par trajectoire en HDF5 (mcwf)
  plots: true
analysis:
  fit_rates: true
  spectrum: true
  spectrum_method: sparse      # ou dense
  spectrum_max_N: 80
```

Exemples fournis dans `configs/` :

| Fichier | Cas | À vérifier |
|---|---|---|
| `oscillateur_amorti.yaml` | \|β⟩ sous perte d'un photon (RK4) | ⟨n⟩ = \|β\|²e^{−κ₁t} |
| `chat_dissipatif_bitflip.yaml` | \|0_L⟩, référence exacte | Γ_X ajusté = Γ_X spectral |
| `chat_dissipatif_parite.yaml` | \|C+⟩, RK4 | Γ_Z ≈ 2κ₁\|α\|² |
| `porte_z_kerr.yaml` | porte Z, états stockés | parité +1 → −0,999 ; Wigner à 3 instants |
| `trajectoires_chat.toml` | Monte-Carlo, 400 trajectoires | comptage de sauts, erreurs types |

## Sorties et interprétation

```
runs/<nom>-<AAAAMMJJ-HHMMSS>-<empreinte>/
├── config.resolved.yaml   configuration complète, rejouable telle quelle
├── metadata.json          version, Python/NumPy/SciPy, plateforme, commit git (+ état modifié), graine, durée, commande
├── summary.json           synthèse (ci-dessous)
├── timeseries.parquet     t, n, parity, Z_L, X_L, purity (+ <obs>_stderr en mcwf)
├── jumps.parquet          mcwf : trajectory, t, channel (un saut par ligne)
├── states.h5              option store_states : t, rho[t, N, N]
├── samples.h5             option store_samples : observables par trajectoire [M, t]
├── run.log                journal JSON lines (horodatage UTC, niveau, événement)
└── figures/               observables.png, decroissance.png, sauts.png, wigner.png
```

L'empreinte est un hachage SHA-256 de la configuration résolue : deux runs de même configuration portent la même empreinte.

**`summary.json`**
- `initial`, `final` : observables au premier et au dernier instant (`final_stderr` en Monte-Carlo).
- `diagnostics` : grandeurs propres au solveur.
  - Communes : `max_trace_error` (dérive de trace maximale).
  - `rk4` : pas utilisé `dt_max`, nombre de pas, `estimated_global_error`.
  - `mcwf` : `max_tail_population` (contrôle de troncature), sauts moyens par trajectoire.
- `rates` :
  - `Gamma_X_fit`, `Gamma_Z_fit` : taux ajustés par régression de ln|y − y∞| sur la seconde moitié de la série, pour exclure le transitoire de relaxation vers la variété du chat ;
  - `Gamma_*_spectral` : taux donnés par le spectre de ℒ ;
  - `Gamma_*_fit_over_spectral` : rapport des deux, qui doit valoir 1 si la dynamique a atteint le régime asymptotique ;
  - `Gamma_Z_theory_2k1nbar` : loi approchée 2κ₁(1 + 2n_th)|α|².

  Quand l'ajustement n'est pas significatif (décroissance de moins de 1 %, signe non constant), le taux vaut `null` et un champ `*_note` donne la raison.
- `jumps` (mcwf) : nombre moyen de sauts par trajectoire et par canal. Pour la perte de photons, l'espérance exacte est κ₁∫⟨n⟩dt.

**Figures d'un run**
- `observables.png` : séries temporelles, avec des bandes ±2σ en Monte-Carlo.
- `decroissance.png` : décroissances en échelle log, avec les exponentielles ajustée et spectrale.
- `sauts.png` : distribution du nombre et des instants des sauts.
- `wigner.png` : fonction de Wigner au début, au milieu et à la fin.

<p align="center"><img src="figures/04_bitflip_vs_phaseflip.png" width="58%" alt="Temps de bit-flip et de phase-flip en fonction de |α|²"></p>

## Utilisation comme bibliothèque

```python
import numpy as np
from catqubit import SystemSpec, logical_basis, spectral_rates
from catqubit.core.solvers import solve_sparse, solve_mcwf

spec = SystemSpec(N=24, alpha=1.5, kappa2=1.0, kappa1=0.01)
z0, _ = logical_basis(spec.N, spec.alpha)
t = np.linspace(0, 100, 201)

if __name__ == "__main__":  # requis par n_jobs > 1 (processus lancés en mode « spawn »)
    sol = solve_sparse(spec, z0, t)  # référence déterministe
    mc = solve_mcwf(spec, z0, t, n_traj=1000, seed=1, n_jobs=4)
    gamma_x, gamma_z = spectral_rates(spec, "sparse")

    print(sol.expect["Z_L"][-1], mc.expect["Z_L"][-1], "±", mc.stderr["Z_L"][-1])
    print(np.exp(-gamma_x * t[-1]))  # ⟨Z_L⟩ asymptotique attendu
```

Avec `n_jobs > 1`, le script qui appelle `solve_mcwf` doit protéger son code principal par `if __name__ == "__main__":` (contrainte de `multiprocessing` en mode *spawn*) ; la CLI et l'application le font déjà.

Les erreurs connues dérivent de `catqubit.errors.CatQubitError` : `ConfigError` (entrée invalide), `TruncationError` et `NumericalInstabilityError` (échec numérique).

## Validation et tests

```bash
python -m pytest -q             # 154 tests (~1 min)
python -m pytest -q -m "not slow"
ruff check . && ruff format --check .
mypy                            # strict sur catqubit/core
```

| Vérification | Résultat |
|---|---|
| Wigner : récurrence de Laguerre contre ⟨DΠD†⟩/π (force brute) | écart < 10⁻¹⁰ ; ∫W = 1 à 10⁻¹³ |
| Oscillateur amorti, bain thermique, déphasage pur (solutions analytiques) | résidus 10⁻¹⁴ (exact), 10⁻¹¹ (RK4) |
| Taux ajustés sur la dynamique contre spectre du liouvillien | rapport 1 à 10⁻³ (tests) et 10⁻⁶ (exemples) |
| Ordre de RK4 | 4,00 |
| Monte-Carlo : moyenne contre Lindblad | écarts réduits < 4,5 ; RMS ∝ M^−0,52 ; ≈ 0,85 × la valeur TCL |
| Monte-Carlo : temps d'attente d'un photon | loi exponentielle (test de Kolmogorov–Smirnov) |
| Monte-Carlo : nombre moyen de sauts | = κ₁∫⟨n⟩dt |
| `sparse` contre `exact` ; spectre creux contre dense | 10⁻¹³ ; Γ_Z à 10⁻¹¹ |
| Reproductibilité | même graine ⇒ résultats identiques bit à bit, quel que soit `n_jobs` |
| Non-régression | `tests/data/reference.json` (régénéré uniquement après un changement voulu) |
| CLI | codes de sortie, absence de résidus, garde-fous d'écrasement, sorties relues |

<p align="center"><img src="figures/05_convergence.png" width="100%" alt="Ordre de RK4, convergence en troncature, convergence statistique du Monte-Carlo"></p>
<p align="center"><img src="figures/06_trajectoires_vs_lindblad.png" width="62%" alt="Trajectoires individuelles, leur moyenne et la solution exacte"></p>

**Résultats physiques** (`python analyse.py`, `resultats.json`)

| Brique | Résultat |
|---|---|
| Porte Z (chat de Kerr, T = 1/K) | fidélité 99,91 % (α = 2) à 99,98 % (α = 3) ; ε_Z = π/(4αT) retrouvé à 0,03 % près pour α ≥ 2 ; fuite hors du qubit à α = 1 (84 %) |
| Phase-flips | Γ_Z = 2κ₁\|α\|² à 0,1 % (\|α\|² = 6) |
| Bit-flips | temps multiplié par 5,6 × 10⁵ entre \|α\|² = 1 et 6 ; pente de ln Γ_X : −2,48 (loi asymptotique −2 à κ₁/κ₂ → 0) |

## Performances

Mesures sur 4 cœurs (chat dissipatif α = 1,5 ; détails dans [docs/benchmarks.md](docs/benchmarks.md)) :

| Méthode | N max | Temps ∝ N^p | À retenir |
|---|---:|---:|---|
| `exact` | 40 | p = 4,95 | référence ; 2,5 s et 164 Mo à N = 40 |
| `sparse` | 100 | p = 4,26 | écart à `exact` ≤ 3,3 × 10⁻¹³ ; 1,9 Mo à N = 40, 41 s à N = 100 |
| `rk4` | 60 | p = 4,64 | limité par la raideur (pas ∝ 1/κ₂N²) |
| `mcwf` | 100 | p = 2,73 | 6 s à N = 80 (100 trajectoires) ; ×1,83 avec 4 processus, résultat identique |
| spectre creux | 100 | p = 1,22 | 50 × plus rapide que le dense à N = 40, et plus précis pour Γ_X < 10⁻⁹ |

Pour la dynamique déterministe au-delà de N ≈ 30, choisir `sparse`.

Pour reproduire les mesures :

```bash
catqubit bench               # complet (~25 min), écrit benchmarks/results/
catqubit bench --quick       # ~30 s
catqubit bench --profile exact
```

Les mesures, le profil et leur analyse sont dans **[docs/benchmarks.md](docs/benchmarks.md)**.

## Note technique (LaTeX / PDF)

`docs/rapport/rapport.pdf` présente le modèle, les méthodes, la validation et les performances. Ses chiffres ne sont pas écrits à la main : `docs/rapport/valeurs.py` les lit dans `resultats.json` et `benchmarks/results/` et produit `valeurs.tex`.

```bash
python analyse.py                      # figures/ et resultats.json
catqubit bench                         # benchmarks/results/
cp benchmarks/results/scaling.png figures/08_benchmark_scaling.png
python docs/rapport/valeurs.py         # docs/rapport/valeurs.tex
cd docs/rapport && latexmk -pdf rapport.tex
```

Compilation : TeX Live (`latexmk`, `babel-french`, `siunitx`, `tikz`, `booktabs`).

## Structure du projet

```
cat-qubit-simulator/
├── catqubit/
│   ├── core/                 # DOMAINE : calcul pur, typé (mypy --strict), sans E/S
│   │   ├── operators.py      # a, a†, n, Π, troncature
│   │   ├── states.py         # Fock, cohérents, chats, base logique, thermique
│   │   ├── wigner.py         # Wigner exacte (Laguerre) + référence force brute
│   │   ├── models.py         # SystemSpec : H et opérateurs de saut, validés
│   │   ├── lindblad.py       # liouvillien dense/creux, spectre par secteur, état stationnaire
│   │   ├── observables.py    # n, Π, Z_L, X_L, pureté
│   │   ├── analysis.py       # ajustement de taux de décroissance
│   │   ├── gates.py          # porte Z, calibration
│   │   ├── diagnostics.py    # invariants → erreurs typées
│   │   └── solvers/          # exact, sparse, rk4, mcwf
│   ├── config.py             # schéma pydantic, YAML/JSON/TOML, surcharges
│   ├── runner.py             # service d'exécution : config → solveur → synthèse
│   ├── storage.py            # PERSISTANCE : dossier de run atomique, Parquet/CSV/HDF5/JSON
│   ├── plotting.py           # figures diagnostiques
│   ├── studies.py            # études numériques réutilisées par analyse.py
│   ├── benchmark.py          # temps, mémoire, scaling, profil
│   ├── logs.py               # console stderr + JSON lines
│   ├── errors.py             # exceptions → codes de sortie
│   ├── cli.py                # INTERFACE : click, aucun calcul
│   └── physics.py            # API historique (compatibilité)
├── configs/                  # exemples de configuration
├── docs/
│   ├── modele.md             # équations, hypothèses, validité, méthodes
│   ├── benchmarks.md         # mesures de performance
│   └── rapport/              # note technique : rapport.tex, valeurs.py → valeurs.tex, rapport.pdf
├── tests/                    # pytest : unitaires, analytiques, statistiques, CLI, non-régression
├── benchmarks/bench.py       # raccourci vers catqubit bench
├── analyse.py                # régénère figures/ et resultats.json
├── app.py                    # application Streamlit (client du moteur)
├── PLAN.md                   # plan et journal de développement
├── LICENSE                   # MIT
└── pyproject.toml
```

## Références

- M. Mirrahimi *et al.*, « Dynamically protected cat-qubits », *New J. Phys.* **16**, 045014 (2014).
- R. Lescanne *et al.*, « Exponential suppression of bit-flips in a qubit encoded in an oscillator », *Nat. Phys.* **16**, 509 (2020).
- A. Grimm *et al.*, « Stabilization and operation of a Kerr-cat qubit », *Nature* **584**, 205 (2020).
- J. Dalibard, Y. Castin, K. Mølmer, « Wave-function approach to dissipative processes in quantum optics », *PRL* **68**, 580 (1992).
- A. H. Al-Mohy, N. J. Higham, « Computing the action of the matrix exponential », *SIAM J. Sci. Comput.* **33**, 488 (2011).

---

<div align="center"><sub>Ismaila AMADOU DEH · M2 Théories Quantiques (QAT), Université de Tours · <a href="https://github.com/IsmailaDEH/Ismaila">autres projets</a> · Licence MIT</sub></div>
