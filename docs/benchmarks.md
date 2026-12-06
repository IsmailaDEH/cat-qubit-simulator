# Performances : mesures, profil, conclusions

Mesures produites par `catqubit bench` (résultats dans `benchmarks/results/`, non suivi par Git ; figure copiée dans `figures/08_benchmark_scaling.png`). Machine : 4 cœurs, 15 Go de RAM, Python 3.13, NumPy/SciPy avec OpenBLAS 0.3.34. Les valeurs absolues dépendent de la machine : seuls les exposants et les rapports se transposent.

## Protocole

- **Problème** : chat dissipatif α = 1,5, κ₂ = 1, κ₁ = 0,01, état initial |C+⟩, t ∈ [0, 5], 21 instants de sortie. Pour le Monte-Carlo : 100 trajectoires depuis |2⟩, κ₁ = 0,2.
- **Temps** : médiane de 3 exécutions (1 seule pour le Monte-Carlo).
- **Mémoire** : pic des allocations Python/NumPy mesuré par `tracemalloc` (les tampons internes de LAPACK n'y figurent pas).
- **Précision** : écart maximal des observables à la référence `exact` (N ≤ 40) ; écart relatif de Γ_Z entre spectre creux et spectre dense.
- **Limites** : une méthode n'est plus lancée au-delà de N = 40 (`exact`, spectre dense), 60 (`rk4`) ou 100 (les autres).

## Résultats

Temps en secondes (pic mémoire en Mo entre parenthèses) :

| N | exact | sparse | rk4 | mcwf | spectre dense | spectre creux |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0,008 (0,34) | 0,013 (0,13) | 0,24 (0,03) | 0,15 (0,48) | 0,001 | 0,005 |
| 16 | 0,037 (4,2) | 0,052 (0,31) | 0,21 (0,09) | 0,18 (0,50) | 0,025 | 0,008 |
| 25 | 0,30 (25) | 0,23 (0,74) | 0,28 (0,20) | 0,42 (0,58) | 0,16 | 0,011 |
| 40 | 2,5 (164) | 1,3 (1,9) | 2,0 (0,52) | 1,4 (0,81) | 1,5 (164) | 0,030 (0,92) |
| 60 | — | 4,6 (4,3) | 12,6 (1,2) | 2,8 (1,3) | — | 0,18 (2,1) |
| 80 | — | 14,3 (7,7) | — | 6,0 (1,8) | — | 0,17 (3,7) |
| 100 | — | 40,8 (12) | — | 11,5 (2,3) | — | 0,35 (5,8) |

Exposant p de t ∝ N^p, ajusté sur les trois plus grands N de chaque méthode :

| Méthode | p | Attendu |
|---|---:|---|
| `exact` | 4,95 | 6 (expm dense N² × N²) ; LAPACK multi-thread réduit l'exposant apparent |
| `sparse` | 4,26 | nnz ∝ N² fois ‖ℒ‖t ∝ N² (dissipation à deux photons) → 4 |
| `rk4` | 4,64 | N³ par évaluation × N² pas (raideur) → 5 |
| `mcwf` | 2,73 | N³ (expm N × N), nombre de sauts indépendant de N |
| spectre dense | 3,95 | 6 ; mesuré sur N = 30–40 seulement, multi-thread |
| spectre creux | 1,22 | LU creuse d'une matrice à O(N²) non-zéros |

**Précision des versions optimisées** (toutes les tailles N ≤ 40) : `sparse` s'écarte de `exact` d'au plus 3,3 × 10⁻¹³ ; `rk4` d'au plus 2,0 × 10⁻¹³ (sur ce problème raide, le pas de stabilité est déjà bien plus fin que ce qu'exige la cible de 10⁻⁹) ; Γ_Z du spectre creux s'accorde avec le dense à 10⁻¹¹ près. Les tests `tests/test_optim.py` imposent ces accords.

**Monte-Carlo parallèle** (N = 16, 2000 trajectoires, 51 instants) :

| n_jobs | temps (s) | accélération | identique au séquentiel |
|---:|---:|---:|:---:|
| 1 | 3,15 | 1,00 | — |
| 2 | 2,11 | 1,49 | oui (bit à bit) |
| 4 | 1,72 | 1,83 | oui (bit à bit) |

Le démarrage des processus (contexte *spawn*) coûte un temps fixe de 0,5 à 0,6 s (mesuré avec 8 trajectoires à N = 16 : 0,009 s en séquentiel, 0,46 s avec 2 processus, 0,64 s avec 4).

## Profil

`catqubit bench --profile exact` (N = 35) : 84 % du temps dans `scipy.linalg.expm` du liouvillien dense, 12 % dans son assemblage (`numpy.kron`), le reste négligeable. Le goulot est donc l'exponentielle dense elle-même, d'où le solveur `sparse` qui ne la forme jamais.

## Anomalie corrigée : sursouscription BLAS du Monte-Carlo

La première campagne donnait au Monte-Carlo des temps erratiques, jusqu’à 188 s à N = 80, soit un exposant apparent de 7,9. Le processus occupait les 4 cœurs (≈ 400 % CPU) pour un calcul séquentiel : OpenBLAS parallélisait des produits N × N et matrice–vecteur trop petits pour amortir ses threads. Re-mesure à N = 80 avec `OPENBLAS_NUM_THREADS=1` : 6,3 s.

Correction : les trajectoires séquentielles s'exécutent sous `threadpoolctl.threadpool_limits(1)`, et les processus fils démarrent déjà avec `OPENBLAS_NUM_THREADS=1`. Résultats après correction : 6,0 s à N = 80, exposant 2,73. Effet de bord souhaité : l'arithmétique est la même en séquentiel et en parallèle, ce qui garantit l'identité bit à bit. L'accélération parallèle mesurée passe de ×2,65 à ×1,83 à 4 processus, parce que la référence séquentielle est désormais plus rapide (3,15 s contre 3,48 s).

## Conclusions

1. **Pour la dynamique déterministe à N > 30, utiliser `sparse`** : même précision que `exact` (10⁻¹³), mémoire divisée par ~85 à N = 40, et seule méthode déterministe praticable à N = 100.
2. **Pour les taux, utiliser le spectre creux** (`analysis.spectrum_method: sparse`, par défaut) : 50 fois plus rapide à N = 40, et plus précis quand Γ_X ≲ 10⁻⁹ (docs/modele.md §10.2).
3. **RK4 n'a pas été optimisé, volontairement** : il est explicite, donc limité par la raideur (h ≲ 2,8/ρ(ℒ), ρ(ℒ) ≈ κ₂N²). Réduire le coût d'une évaluation ne change pas le nombre de pas. Il reste le solveur d'ordre connu sans assemblage de ℒ.
4. **Monte-Carlo** : le plus économe en mémoire et en temps à grand N pour ⟨O⟩ à précision statistique donnée ; le parallélisme ne vaut que pour des calculs de plus de quelques secondes.

## Reproduire

```bash
catqubit bench -o benchmarks/results          # ~25 min
catqubit bench --quick                        # ~30 s
catqubit bench --profile exact                # ajoute profile_exact.txt
cp benchmarks/results/scaling.png figures/08_benchmark_scaling.png
```
