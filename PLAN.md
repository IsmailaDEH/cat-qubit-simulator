# PLAN — `catqubit` : moteur de simulation de qubits de chat dissipatifs

> Statut : plan validé le 2026-12-06 (choix par défaut : ce dépôt, Parquet + HDF5 + JSON, `click`, rapport LaTeX).

## 0. État des lieux (inspection du 2026-12-06)

| Élément | Constat |
|---|---|
| Dépôt cible | `cat-qubit-simulator` (branche `claude/great-johnson-hm26q2`, arbre propre) |
| Code existant | `catqubit/physics.py` (240 l.) : états cohérents/chats exacts, Wigner (récurrence de Laguerre), chat de Kerr + calibration porte Z, liouvillien dense + spectre par secteur de parité |
| Interfaces | `app.py` (Streamlit), `analyse.py` (script figures + `resultats.json`, logique et sortie mêlées, chemins relatifs au fichier) |
| Tests | 16 tests `pytest` (cas analytiques, comparaisons force brute), CI GitHub Actions Python 3.12 |
| Manques | pas de `pyproject.toml`, pas de typage vérifié ni de linter, pas d'intégration temporelle (seulement spectres), aucune simulation stochastique, pas de config, pas de CLI, pas de graines, pas de logs, sorties non structurées, pas de benchmark |
| Environnement | Python 3.13, 4 cœurs, 15 Go RAM ; `numpy 2.5`, `pydantic 2`, `PyYAML`, `click`, `pandas`, `mypy`, `pytest` présents ; `scipy`, `matplotlib`, `pyarrow`, `h5py`, `ruff` à installer (PyPI accessible) ; **pas de TeX installé** (apt sans `texlive`) |

Les deux autres dépôts (`Ismaila` : portfolio de 12 projets ; `Ismaila-Physics` : app Streamlit) ne sont pas touchés.

## 1. Objectif

Transformer le dépôt en un **moteur de simulation reproductible** de l'oscillateur bosonique ouvert (qubit de chat), utilisable :
- comme **bibliothèque Python typée** (`import catqubit`) ;
- via une **CLI** (`catqubit run config.yaml`, `sweep`, `plot`, `bench`…) ;
- via l'application Streamlit existante, réécrite comme simple client du moteur.

Physique couverte : équation maîtresse de Lindblad
$$\dot\rho = -i[H,\rho] + \sum_k \Big(L_k\rho L_k^\dagger - \tfrac12\{L_k^\dagger L_k,\rho\}\Big),$$
avec $H$ = chat de Kerr ($-K a^{\dagger2}a^2 + \varepsilon_2(a^{\dagger2}+a^2)$) + commande $\varepsilon_Z(a+a^\dagger)$, et $L_2=\sqrt{\kappa_2}(a^2-\alpha^2)$, $L_1=\sqrt{\kappa_1}a$, $L_\varphi=\sqrt{\kappa_\varphi}a^\dagger a$, optionnellement bruit thermique $\sqrt{\kappa_1 n_{th}}\,a^\dagger$.

Trois solveurs, du plus simple (référence) au plus rapide :
1. **Référence exacte** : $\rho(t)=e^{\mathcal L t}\rho_0$ (exponentielle du liouvillien dense, petits $N$).
2. **Intégrateur RK4 à pas fixe** sur $\rho$ (contrôle d'ordre de convergence).
3. **Trajectoires quantiques Monte-Carlo** (dépliement en sauts, graines contrôlées) : moyenne $\to$ Lindblad en $1/\sqrt{N_{traj}}$, statistiques de sauts (comptage de photons perdus, temps de bit-flip).

Puis optimisation (liouvillien creux + `expm_multiply`, réduction par secteur de parité, trajectoires vectorisées / multiprocessus), toujours comparée à la référence.

## 2. Architecture cible

```
cat-qubit-simulator/
├── pyproject.toml            # paquet installable, dépendances, ruff, mypy, pytest
├── catqubit/
│   ├── __init__.py           # API publique (rétro-compatible avec l'actuelle)
│   ├── core/                 # DOMAINE — pur calcul, aucune E/S
│   │   ├── operators.py      # a, a†, parité, troncature
│   │   ├── states.py         # cohérents, chats, |±α⟩, base logique
│   │   ├── wigner.py         # Wigner exacte + référence force brute
│   │   ├── models.py         # Hamiltoniens et opérateurs de saut (dataclasses figées)
│   │   ├── lindblad.py       # liouvillien dense/creux, spectre par secteur
│   │   ├── solvers/
│   │   │   ├── exact.py      # e^{Lt} (référence)
│   │   │   ├── rk4.py        # RK4 pas fixe
│   │   │   └── mcwf.py       # trajectoires Monte-Carlo
│   │   ├── gates.py          # porte Z, calibration
│   │   └── diagnostics.py    # trace, hermiticité, positivité, troncature → erreurs typées
│   ├── config.py             # schéma pydantic, chargement YAML/JSON/TOML, valeurs par défaut
│   ├── io.py                 # PERSISTANCE — dossier de run, Parquet/CSV, HDF5, JSON, métadonnées
│   ├── plotting.py           # figures diagnostiques (matplotlib, backend Agg)
│   ├── logging.py            # logs structurés (JSON lines fichier + console concise)
│   ├── errors.py             # hiérarchie d'exceptions → codes de sortie
│   └── cli.py                # INTERFACE — click ; aucun calcul ici
├── configs/                  # exemples : decay_coherent.yaml, bitflip.yaml, zgate.yaml, sweep_alpha.yaml
├── benchmarks/bench.py       # temps, mémoire, scaling, profil cProfile
├── docs/
│   ├── modele.md             # équations, hypothèses, unités, validité
│   └── rapport/rapport.tex   # note technique LaTeX → PDF
├── tests/                    # unitaires, analytiques, convergence, statistiques, CLI, non-régression
├── app.py                    # Streamlit (client du moteur)
└── analyse.py                # conservé : appelle la CLI/les fonctions pour régénérer figures/
```

Conventions : unités sans dimension (temps en $1/\kappa_2$ ou $1/K$ selon le modèle, documenté) ; `numpy.random.Generator` + `SeedSequence` passés explicitement, jamais d'état global ; aucun chemin absolu (tout relatif au dossier de sortie passé en argument) ; type hints partout, `mypy --strict` sur `catqubit/core`.

## 3. Phases incrémentales

Chaque phase : tests verts + `ruff` + `mypy` → mise à jour de ce fichier → commit atomique.

### Phase 1 — Socle : paquet, outillage, documentation du modèle
- `pyproject.toml` (installable `pip install -e ".[dev]"`), ruff (lint + format), mypy, pytest ; CI mise à jour (3.12 + 3.13, ruff, mypy, pytest).
- Découpage de `physics.py` en `core/` **sans changer les résultats** ; `catqubit/__init__.py` réexporte l'API actuelle (app.py et analyse.py inchangés fonctionnellement).
- `docs/modele.md` : conventions (quadratures, vectorisation colonne, Wigner normalisée), Hamiltoniens, opérateurs de Lindblad, hypothèses (troncature de Fock, référentiel tournant, Markov), unités, domaines de validité (gap $4K\alpha^2 \gg \varepsilon_Z$, $\kappa_1 \ll \kappa_2$…).
- `errors.py` + `diagnostics.py` : `TruncationError` (poids hors troncature > tolérance), `NumericalInstabilityError` (dérive de trace, perte d'hermiticité/positivité).
- **Critère** : les 16 tests existants passent à l'identique + tests des diagnostics.

### Phase 2 — Intégration temporelle de référence (exact + RK4)
- Documenter dans `modele.md` : schéma RK4 sur $\dot\rho=\mathcal L\rho$, stabilité ($\Delta t\,|\lambda_{max}(\mathcal L)| \lesssim 2{,}78$), propagateur exact.
- Observables : $\langle n\rangle$, $\langle \Pi\rangle$, $\langle X_L\rangle,\langle Z_L\rangle$, pureté, fidélité.
- **Tests analytiques** :
  - oscillateur amorti : $|\alpha\rangle \to |\alpha e^{-\kappa_1 t/2}\rangle$, $\langle n\rangle = |\alpha|^2 e^{-\kappa_1 t}$ ;
  - parité d'un état cohérent sous perte : $\langle\Pi\rangle(t)=e^{-2|\alpha|^2 e^{-\kappa_1 t}}$ ;
  - déphasage pur : populations de Fock constantes, cohérences $\rho_{mn}\propto e^{-\kappa_\varphi (m-n)^2 t/2}$ ;
  - cohérence spectre ↔ dynamique : taux $\Gamma_X$, $\Gamma_Z$ ajustés sur $\rho(t)$ = valeurs propres du liouvillien (phase 0).
- **Invariants** : $\mathrm{Tr}\,\rho = 1$, $\rho=\rho^\dagger$, $\lambda_{min}(\rho) \ge -\epsilon$.
- **Convergence** : ordre RK4 mesuré $= 4 \pm 0{,}1$ contre la référence exacte ; convergence en troncature $N$.

### Phase 3 — Monte-Carlo : trajectoires quantiques
- Documenter l'algorithme (Hamiltonien effectif non hermitien $H_{eff}=H-\tfrac i2\sum L_k^\dagger L_k$, tirage du temps de saut par décroissance de la norme, choix du canal $\propto \|L_k\psi\|^2$), la variance et l'erreur statistique.
- Graine configurable ; flux indépendants par trajectoire via `SeedSequence.spawn` (résultat identique quel que soit le découpage en lots/processus).
- **Tests statistiques** : moyenne des trajectoires = Lindblad à $3\sigma$ ; erreur $\propto N_{traj}^{-1/2}$ (pente $-0{,}5 \pm 0{,}1$) ; norme de chaque trajectoire = 1 ; même graine ⇒ résultats bit-à-bit identiques ; nombre moyen de sauts $\kappa_1\!\int\!\langle n\rangle dt$ ; distribution des temps de bit-flip ≈ exponentielle de taux $\Gamma_X$ (test KS).

### Phase 4 — Tranche verticale CLI + configuration + sorties
- Schéma pydantic (validation des bornes : $N\ge2$, taux $\ge0$, $T>0$, solveur connu…), formats YAML/JSON/TOML, valeurs par défaut explicites.
- Commandes :
  - `catqubit validate CONFIG` — vérifie la config (et la troncature) sans calculer ;
  - `catqubit run CONFIG [-o DIR] [--seed S] [--force]` — simulation → dossier de run ;
  - `catqubit sweep CONFIG --param alpha=1:3:9` — balayage paramétrique ;
  - `catqubit show RUN` / `catqubit list [DIR]` — synthèse des runs ;
  - `catqubit plot RUN` — figures diagnostiques ;
  - `catqubit bench` — (phase 6).
- Dossier de run : `config.resolved.yaml`, `metadata.json` (version, hash git, versions des libs, graine, durée, plateforme), `timeseries.parquet` (repli CSV si pyarrow absent), `states.h5` (ρ(t) optionnel), `summary.json` (taux ajustés, erreurs, invariants), `run.log` (JSON lines).
- UX / sécurité : pas d'écrasement sans `--force` (écriture dans un dossier temporaire puis renommage atomique), interruption Ctrl-C propre, messages d'erreur explicites ; codes de sortie : `0` succès, `1` erreur interne, `2` config/usage invalide, `3` échec numérique (troncature, instabilité), `130` interruption.
- Tests d'intégration CLI (`click.testing.CliRunner`, `tmp_path`) : happy path, config invalide, fichier manquant, run existant, sortie illisible.

### Phase 5 — Visualisations diagnostiques et non-régression
- `plotting.py` : dynamique des observables + référence analytique, résidus, convergence (pas de temps, $N$, $N_{traj}$), histogrammes de sauts / temps de bit-flip, Wigner à plusieurs instants, tableau de synthèse.
- `analyse.py` et `app.py` réécrits comme clients du moteur (aucun calcul dans l'interface).
- Tests de **non-régression** : `tests/data/reference_*.json` (valeurs de référence figées avec tolérance), comparés à chaque exécution.

### Phase 6 — Benchmarks, profilage, optimisation
- `benchmarks/bench.py` : temps (médiane de répétitions), pic mémoire (`tracemalloc` + RSS), scaling en $N$ (dense $O(N^6)$ vs creux), en $T$ et en $N_{traj}$ ; profil `cProfile` des goulots ; résultats en CSV/JSON + figure log-log.
- Optimisations candidates (uniquement si mesurées utiles) : liouvillien `scipy.sparse` + `expm_multiply`, réduction aux secteurs de parité, RK4 en forme matricielle ($O(N^3)$ au lieu de $O(N^4)$), trajectoires par lots vectorisés et/ou `multiprocessing`.
- **Preuve de cohérence** : chaque solveur optimisé comparé à la référence (écart max sur $\rho(t)$ < $10^{-10}$ déterministe ; à $3\sigma$ pour le Monte-Carlo, et bit-à-bit à graine égale entre séquentiel et parallèle).

### Phase 7 — Documentation finale et rapport LaTeX
- `README.md` : présentation, installation, modèle, démarrage rapide, toutes les commandes et options, exemples de configs, interprétation des sorties, structure du projet.
- `docs/rapport/rapport.tex` → PDF : note technique (modèle, schémas, validation, convergence, benchmarks) ; compilation via `tectonic` ou TeX Live si installable (sinon le `.tex` est livré et compilable, la limite sera signalée).
- Nettoyage : `.gitignore` (runs/, caches, artefacts LaTeX), aucun fichier temporaire suivi, CI complète verte.

## 4. Critères d'acceptation globaux
- `pip install -e ".[dev]"` puis `pytest`, `ruff check`, `mypy` passent sans erreur.
- `catqubit run configs/<exemple>.yaml` et `python analyse.py` fonctionnent sans intervention manuelle.
- Chaque solveur est validé contre un résultat analytique ou la référence exacte, avec tolérance documentée.

## 5. Points à valider
1. **Dépôt cible** : `cat-qubit-simulator` (proposé). Alternative : un nouveau projet 13 dans `Ismaila`.
2. **Formats de sortie** : Parquet (séries) + HDF5 (états ρ(t)) + JSON (synthèse) — d'accord, ou CSV seul pour limiter les dépendances ?
3. **CLI** en `click` (déjà installé) — ou `typer` ?
4. **Rapport LaTeX/PDF** en phase 7 — à conserver ?

## 6. Journal des phases

### Phase 1 — terminée
- Paquet installable (`pyproject.toml`), ruff + mypy configurés, CI (Python 3.12/3.13 : lint, types, tests).
- `physics.py` découpé en `core/{operators,states,wigner,models,lindblad,gates,diagnostics}.py` ; `physics.py` reste comme module de compatibilité ; `SystemSpec` (dataclass figée et validée) décrit H et les L_k, y compris le bain thermique.
- `errors.py` (codes 2/3) et `diagnostics.py` (trace, hermiticité, positivité, norme, NaN, troncature a priori et a posteriori).
- `docs/modele.md` §1–7.
- 25 nouveaux tests (41 au total).
- **Non-régression** : `analyse.py` redonne `resultats.json` à 10⁻⁹ près, sauf Γ_X(|α|² = 6) ≈ 7 × 10⁻¹⁰ (écart 0,3 %). Cette valeur est au plancher de précision de la diagonalisation dense (ε_machine‖ℒ‖ ~ 10⁻¹²) et l'écart vient de la version de LAPACK. À traiter en phase 6 (valeur propre la plus proche de 0 par shift-invert).

### Phase 2 — terminée
- `core/solvers/` : `solve_exact` (propagateur e^{ℒΔt}, réutilisé sur grille uniforme) et `solve_rk4` (forme matricielle O(N³), instants de sortie atteints exactement) ; `Solution`, `Tolerances`, contrôles d'invariants à chaque instant de sortie (l'erreur indique l'instant fautif).
- `core/observables.py` (n, Π, Z_L, X_L, pureté) ; `steady_state` dans `lindblad.py`.
- `docs/modele.md` §8 : schémas, stabilité, calibration du pas, solutions analytiques.
- Tests (24) : oscillateur amorti, bain thermique, déphasage pur, chat de Kerr commandé (= fidélité de la porte Z), taux Γ_X et Γ_Z ajustés sur la dynamique = spectre à 10⁻³, état stationnaire, RK4 vs référence (< 10⁻⁸), **ordre 4 mesuré**, calibration du pas (erreur < 3 × cible), instabilité détectée, troncature détectée en cours d'évolution, entrées invalides.
- Constat : le pas de stabilité garanti suffit pour les problèmes raides (~10⁻¹²) mais pas pour les problèmes lents (2 × 10⁻⁷) ; d'où la calibration par doublement de pas.

### Phase 3 — terminée
- `core/solvers/mcwf.py` : trajectoires quantiques par la méthode du temps d'attente. La propagation est exacte (e^{−iH_eff Δt}) et l'instant de saut est localisé par la méthode de Brent : le processus est exact en loi, sans erreur de pas de temps. Les états initiaux mixtes sont échantillonnés sur leur décomposition spectrale. Un générateur PCG64 est attribué par trajectoire (`SeedSequence.spawn`) : la trajectoire i ne dépend pas du nombre total de trajectoires, ce qui permet le découpage en lots ou en processus. Le contrôle de troncature a posteriori porte sur la population moyenne des 2 derniers niveaux.
- `MCSolution` : moyennes, erreurs types, comptages de sauts par canal, instants et canaux des sauts, échantillons par trajectoire (optionnels).
- `docs/modele.md` §9.
- Tests (13) :
  - accord avec Lindblad (écarts réduits < 4,5) sur 3 cas : chat dissipatif, Kerr commandé avec bain thermique, état initial mixte ;
  - erreur RMS en M^{−1/2}, pente et amplitude TCL ;
  - reproductibilité bit à bit et stabilité par préfixe ;
  - dynamique unitaire sans saut retrouvée à 10⁻¹⁰ ;
  - nombre moyen de sauts = κ₁∫⟨n⟩dt ;
  - temps d'attente exponentiel (test de Kolmogorov–Smirnov) ;
  - norme des trajectoires conservée ;
  - troncature détectée ; entrées invalides.
- Limite documentée : la pureté Tr ρ² n'est pas estimée par ce solveur, car elle n'est pas linéaire en ρ.

### Phase 4 — terminée
- `config.py` : schéma pydantic strict (clés inconnues refusées, bornes, cohérence entre options), `N: auto`, formats YAML/JSON/TOML, surcharges `--set cle=valeur`, empreinte SHA-256 de la configuration résolue.
- `runner.py` (service d'exécution sans E/S) : choix du solveur, garde-fou mémoire (`solver.max_memory_gb`), synthèse (valeurs finales, diagnostics, Γ ajustés, spectraux et théoriques, sauts moyens).
- `storage.py` (nommé ainsi plutôt que `io.py` pour ne pas masquer le module standard) :
  - le dossier de run est écrit sous un nom temporaire puis renommé ; `--force` ne remplace qu'un dossier créé par catqubit ;
  - fichiers : Parquet ou CSV (séries, sauts), HDF5 (ρ(t), échantillons), JSON (synthèse, métadonnées : versions, plateforme, commit git, graine, commande) ;
  - relecture avec détection des runs corrompus.
- `logs.py` : console sur stderr (`-v`, `-vv`, `-q`), journal JSON lines `run.log`.
- `cli.py` : `validate`, `run`, `sweep` (produit cartésien, tous les points validés avant tout calcul), `show`, `list`. Codes de sortie : 0, 1, 2, 3 et 130 (interruption, sans résidu). Commande `catqubit` et `python -m catqubit`.
- `configs/` : 5 exemples (oscillateur amorti, bit-flip, parité, porte Z, trajectoires en TOML).
- Bugs trouvés par les tests et corrigés :
  - PyYAML lit `1:2` comme le nombre sexagésimal 62 ; le parseur de `--param` le refuse désormais ;
  - `coherent()` renvoyait des NaN pour |α| ≫ √N ; il lève maintenant `TruncationError`.
- Tests (41) : configuration (erreurs localisées, formats, exemples fournis), codes de sortie, contenu des sorties, écrasement et garde-fou, échec numérique sans résidu, interruption, erreur inattendue, reproductibilité par graine, HDF5, `show`, `list`, `sweep`, séparation des couches.

### Phase 5 — terminée
- `plotting.py` :
  - figures par run : observables (bandes ±2σ en Monte-Carlo), décroissances en échelle log avec les taux ajustés et spectraux, sauts (comptage et instants), Wigner à plusieurs instants ;
  - figure de balayage ;
  - commande `catqubit plot RUN|SWEEP`, figures générées aussi par `run` et `sweep` (désactivables).
- `studies.py` : études numériques en calcul pur (Wigner, porte Z, durées de vie, ordre de RK4, troncature, convergence du Monte-Carlo, trajectoires contre Lindblad, résidus analytiques).
- `analyse.py` réécrit comme simple client (~22 s) : figures 01 à 07 et `resultats.json`.
  - Résultats : ordre RK4 = 4,003 ; pente Monte-Carlo = −0,52 ; RMS/TCL ≈ 0,85 ; résidus analytiques 10⁻¹⁴ (exact), 10⁻¹¹ (RK4) ; écart réduit Monte-Carlo max = 1,96.
- `app.py` réécrit comme client du moteur, avec un 4ᵉ onglet « Dynamique » qui utilise le même service que `catqubit run`.
- Non-régression : `tests/data/reference.json`, régénérable par `tests/data/make_reference.py` uniquement après un changement voulu des résultats.
- Tests (14) : non-régression (8 grandeurs), figures produites selon le type de run, commande `plot`, figure de balayage, application Streamlit (`AppTest`).

### Phase 6 — terminée
- **Solveur `sparse`** (§10.1) : liouvillien CSR + `expm_multiply`. Écart à `exact` ≤ 3,3 × 10⁻¹³ (N ≤ 40) ; 1,9 Mo contre 164 Mo à N = 40 ; seul solveur déterministe praticable à N = 100 (41 s).
- **Spectre creux** (§10.2) : shift-invert sur chaque secteur de parité ; σ = 0 (impair), σ = −10⁻⁶‖ℒ‖₁ (pair, un σ trop petit dégradait Γ_Z à 10⁻⁷). 50 fois plus rapide à N = 40 et plus précis : le Γ_X dense à |α|² = 6 est faux de 0,18 % (plancher ε‖ℒ‖). `lifetimes_study`, `runner` et l'état stationnaire l'utilisent par défaut (`analysis.spectrum_method`).
- **Monte-Carlo parallèle** (§10.3) : `n_jobs` processus (*spawn*), graines `SeedSequence.spawn` par trajectoire → identique bit à bit. ×1,49 (2 processus), ×1,83 (4) ; coût fixe de démarrage 0,5–0,6 s.
- **Anomalie diagnostiquée et corrigée** : temps Monte-Carlo erratiques (188 s à N = 80, exposant apparent 7,9). Cause : OpenBLAS multi-thread sur des matrices N × N trop petites (400 % CPU en séquentiel). Correction : `threadpoolctl.threadpool_limits(1)` en séquentiel (nouvelle dépendance), variables BLAS à 1 dans les fils. Après : 6,0 s, exposant 2,73.
- **Benchmark** : `catqubit bench` (temps médian, pic `tracemalloc`, précision contre la référence, exposants, profil `cProfile`, accélération parallèle) ; exposants mesurés : exact 4,95, sparse 4,26, rk4 4,64, mcwf 2,73, spectre dense 3,95, spectre creux 1,22. Profil de `exact` : 84 % dans `expm`.
- RK4 non optimisé, volontairement : explicite, donc limité par la raideur (nombre de pas ∝ κ₂N²).
- Documentation : `docs/modele.md` §10, `docs/benchmarks.md`, figure `figures/08_benchmark_scaling.png` ; `analyse.py` relancé (Γ_X par spectre creux).
- Tests (21, `tests/test_optim.py`) : accord sparse/exact, spectre creux/dense, état stationnaire creux, nnz ≤ 12N², identité bit à bit séquentiel/parallèle, méthodes invalides refusées, CLI avec `sparse`, `catqubit bench --quick`.

### Phase 7 — terminée
- `docs/rapport/rapport.tex` → `rapport.pdf` (9 pages, TeX Live + `latexmk`, compilation sans avertissement) : modèle, méthodes, architecture (TikZ), validation, résultats physiques, performances, reproduction, limites.
- Aucun chiffre recopié à la main dans le rapport : `docs/rapport/valeurs.py` lit `resultats.json` et `benchmarks/results/` et écrit `valeurs.tex` (macros `\val…`).
- `README.md` finalisé : synthèse des performances, section « Note technique », 154 tests. Le snippet bibliothèque a été exécuté : il plantait avec `n_jobs = 4` sans garde `if __name__ == "__main__"` (mode *spawn*) ; garde ajoutée et contrainte documentée.
- `LICENSE` (MIT) ajouté ; artefacts LaTeX, `runs/` et `benchmarks/results/` ignorés par Git ; arbre propre.
- Vérifications finales : 154 tests, `ruff check`, `ruff format --check`, `mypy` sans erreur.

## 7. Avancement

| Phase | Statut | Commit |
|---|---|---|
| 0 — Plan | ✅ validé | `PLAN.md` |
| 1 — Socle | ✅ 41 tests, ruff, mypy (strict sur `core/`) | voir journal |
| 2 — Intégration de référence | ✅ 65 tests | voir journal |
| 3 — Monte-Carlo | ✅ 78 tests | voir journal |
| 4 — CLI, config, sorties | ✅ 119 tests | voir journal |
| 5 — Figures, non-régression | ✅ 133 tests | voir journal |
| 6 — Benchmarks, optimisation | ✅ 154 tests | voir journal |
| 7 — Documentation, rapport | ✅ rapport PDF, README final | voir journal |
