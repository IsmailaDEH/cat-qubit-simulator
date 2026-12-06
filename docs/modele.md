# Modèle physique et méthodes numériques

Ce document fixe les équations, hypothèses, unités et domaines de validité de chaque brique de `catqubit`. Toute méthode est documentée ici **avant** d'être implémentée ; les tests renvoient aux numéros de section.

---

## 1. Conventions

| Objet | Convention |
|---|---|
| Unités | $\hbar = 1$. Tous les paramètres sont **sans dimension** : on choisit une échelle de fréquence de référence (en pratique $\kappa_2$ pour le chat dissipatif, $K$ pour le chat de Kerr) et les temps sont exprimés dans l'unité inverse. |
| Espace de Hilbert | Fock tronqué $\mathcal H_N = \mathrm{span}\{\lvert 0\rangle,\dots,\lvert N-1\rangle\}$. |
| Opérateurs | $a\lvert n\rangle = \sqrt n\,\lvert n-1\rangle$ (éléments de matrice exacts), $a^\dagger = (a)^\dagger$, $\Pi = e^{i\pi a^\dagger a} = \mathrm{diag}((-1)^n)$. |
| Quadratures | $x = (a+a^\dagger)/\sqrt2$, $p = (a-a^\dagger)/(i\sqrt2)$, $[x,p]=i$. |
| Wigner | $\iint W\,dx\,dp = 1$, $W_{\text{vide}} = e^{-x^2-p^2}/\pi$, $W(0,0) = \langle\Pi\rangle/\pi$. |
| Vectorisation | Par colonnes : $\mathrm{vec}(A\rho B) = (B^{T}\otimes A)\,\mathrm{vec}(\rho)$, l'élément $\rho_{mn}$ a l'indice $m + Nn$. |
| Aléatoire | Générateurs `numpy.random.Generator` (PCG64) initialisés par une graine explicite ; aucun état global. |

**Artefact de troncature.** Dans $\mathcal H_N$, $[a,a^\dagger] = \mathbb 1 - N\lvert N-1\rangle\langle N-1\rvert$. Les résultats ne sont fiables que si la population des derniers niveaux reste négligeable ; c'est contrôlé (§6).

## 2. États

- **Cohérent** : $\lvert\alpha\rangle = \sum_n c_n\lvert n\rangle$, $c_n = e^{-|\alpha|^2/2}\alpha^n/\sqrt{n!}$, calculé en log (`gammaln`) pour éviter tout dépassement, puis renormalisé sur $\mathcal H_N$. Poids perdu : $\varepsilon_N(\alpha) = 1 - \sum_{n<N} |c_n|^2$.
- **Chats** : $\lvert C_\pm\rangle = (\lvert\alpha\rangle \pm \lvert-\alpha\rangle)/\mathcal N_\pm$, $\mathcal N_\pm^2 = 2(1 \pm e^{-2|\alpha|^2})$ ; états propres de $\Pi$ de valeurs $\pm1$.
- **Base logique** : $\lvert 0_L\rangle = (\lvert C_+\rangle + \lvert C_-\rangle)/\sqrt2 \approx \lvert{+\alpha}\rangle$, $\lvert 1_L\rangle = (\lvert C_+\rangle - \lvert C_-\rangle)/\sqrt2 \approx \lvert{-\alpha}\rangle$, exactement orthonormée ; l'écart à $\lvert\pm\alpha\rangle$ est $O(e^{-2|\alpha|^2})$.
- **Observables logiques** : $Z_L = \lvert 0_L\rangle\langle 0_L\rvert - \lvert 1_L\rangle\langle 1_L\rvert$ (bit-flip ↔ décroissance de $\langle Z_L\rangle$), $X_L = \lvert C_+\rangle\langle C_+\rvert - \lvert C_-\rangle\langle C_-\rvert$ ; en pratique on suit aussi $\langle\Pi\rangle$, défini sur tout l'espace (phase-flip ↔ décroissance de $\langle\Pi\rangle$).

## 3. Fonction de Wigner

$W(x,p) = \sum_{m,n}\rho_{mn}W_{mn}(x,p)$, les $W_{mn}$ (fonctions de Wigner des projecteurs $\lvert m\rangle\langle n\rvert$, polynômes de Laguerre) étant obtenues par la récurrence

$W_{0n} = \frac{2A}{\sqrt n}W_{0,n-1}$, $W_{mn} = \frac{2A\,W_{m,n-1} - \sqrt m\,W_{m-1,n-1}}{\sqrt n}$, $W_{00} = e^{-2|A|^2}/\pi$, $A = (x+ip)/\sqrt2$.

Coût $O(N^2)$ par point, exact pour l'état tronqué. Référence de test : $W = \langle D(\beta)\Pi D(\beta)^\dagger\rangle/\pi$ calculé par exponentielle de matrice dans un espace élargi ($N+40$).

## 4. Modèle : oscillateur stabilisé en chat

Référentiel tournant à la demi-fréquence de pompe, approximation séculaire (RWA), bain markovien.

**Hamiltonien**

$$H = -K\,a^{\dagger2}a^2 + K\alpha^2\,(a^{\dagger2}+a^2) + \varepsilon_Z\,(a+a^\dagger) = -K\,(a^{\dagger2}-\alpha^2)(a^2-\alpha^2) + K\alpha^4 + \varepsilon_Z(a+a^\dagger).$$

Pour $\varepsilon_Z = 0$, $\lvert\pm\alpha\rangle$ sont états propres dégénérés (valeur propre $K\alpha^4$), séparés du reste du spectre par un gap $\approx 4K\alpha^2$.

**Équation maîtresse de Lindblad**

$$\dot\rho = \mathcal L\rho = -i[H,\rho] + \sum_k \mathcal D[L_k]\rho,\qquad \mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L,\rho\}.$$

| Canal | Opérateur | Rôle |
|---|---|---|
| Deux photons | $L_2 = \sqrt{\kappa_2}\,(a^2-\alpha^2)$ | stabilise la variété $\{\lvert\pm\alpha\rangle\}$ ($L_2\lvert\pm\alpha\rangle = 0$) |
| Perte d'un photon | $L_1 = \sqrt{\kappa_1(1+n_{th})}\,a$ | phase-flips ($a$ change la parité) |
| Gain thermique | $L_+ = \sqrt{\kappa_1 n_{th}}\,a^\dagger$ | idem, bain à température finie |
| Déphasage | $L_\varphi = \sqrt{\kappa_\varphi}\,a^\dagger a$ | diffusion de phase, bit-flips activés |

Paramètres (`SystemSpec`) : $N\ge2$ entier ; $\alpha,\kappa_2,\kappa_1,\kappa_\varphi,n_{th}\ge0$ ; $K,\varepsilon_Z$ réels finis. Toute violation lève `ConfigError` (code de sortie 2).

**Domaines de validité.**
- Troncature : $\varepsilon_N(\alpha) \ll$ tolérance visée ; par défaut $N = \max(20, N_{10^{-12}}(\alpha) + 8)$ pour les spectres.
- Porte Z : $\varepsilon_Z \ll 4K\alpha^2$ (sinon fuite hors du qubit) ; elle n'est utile que si $\alpha \gtrsim 1{,}5$.
- Chat dissipatif : loi $\Gamma_Z \approx 2\kappa_1|\alpha|^2$ pour $\kappa_1 \ll \kappa_2$ et $|\alpha|^2 \gtrsim 1$ ; loi $\Gamma_X \propto e^{-2|\alpha|^2}$ asymptotique (pente effective différente à $\kappa_1/\kappa_2$ fini).
- Markov/RWA : $\kappa_i, K, \varepsilon_Z \ll$ fréquence du mode (hors du modèle, hypothèse de départ).

## 5. Spectre du liouvillien par secteur de parité

$\mathcal L$ est assemblé densément ($N^2\times N^2$) :

$$\mathcal L = -i(\mathbb 1\otimes H - H^T\otimes\mathbb 1) + \sum_k \Big(\bar L_k\otimes L_k - \tfrac12\,\mathbb 1\otimes L_k^\dagger L_k - \tfrac12\,(L_k^\dagger L_k)^T\otimes\mathbb 1\Big).$$

Conservation de la trace : $\mathrm{vec}(\mathbb 1)^\dagger\mathcal L = 0$ (testé).

Si $\varepsilon_Z = 0$, $H$ et tous les $L_k$ changent $n$ d'un nombre défini de quanta, donc $\mathcal L$ préserve la parité de $m+n$ pour $\rho_{mn}$ : on diagonalise séparément les secteurs pair et impair.
- **Secteur pair** : contient l'état stationnaire (valeur propre 0) ; le plus petit taux non nul est $\Gamma_Z$ (relaxation de $\langle\Pi\rangle$ ; nul si $\kappa_1 = 0$, la parité étant alors conservée).
- **Secteur impair** : le plus petit taux est $\Gamma_X$ (cohérences $\lvert C_+\rangle\langle C_-\rvert$, i.e. bit-flip).

Coût : diagonalisation dense $O(N^6)$ ; limite pratique $N \lesssim 45$.

## 6. Contrôles numériques (diagnostics)

| Invariant | Mesure | Erreur levée |
|---|---|---|
| Trace | $\lvert\mathrm{Tr}\rho - 1\rvert$ | `NumericalInstabilityError` |
| Hermiticité | $\max\lvert\rho-\rho^\dagger\rvert$ | `NumericalInstabilityError` |
| Positivité | $\lambda_{\min}(\rho) \ge -\mathrm{tol}$ | `NumericalInstabilityError` |
| Norme (état pur) | $\lvert\lVert\psi\rVert - 1\rvert$ | `NumericalInstabilityError` |
| Valeurs finies | absence de NaN/inf | `NumericalInstabilityError` |
| Troncature a priori | $\varepsilon_N(\alpha)$ | `TruncationError` |
| Troncature a posteriori | population des 2 derniers niveaux | `TruncationError` |

Ces erreurs ont le code de sortie 3 dans la CLI.

## 7. Porte Z sur un chat de Kerr

Projetée sur $\{\lvert\pm\alpha\rangle\}$, $a + a^\dagger \approx 2\alpha Z_L$ ; la commande réalise $U = e^{-2i\varepsilon_Z\alpha T Z_L}$, qui envoie $\lvert C_+\rangle \to \lvert C_-\rangle$ pour $2\varepsilon_Z\alpha T = \pi/2$, d'où $\varepsilon_Z^{th} = \pi/(4\alpha T)$. La calibration maximise $F(\varepsilon_Z) = \lvert\langle C_-\rvert e^{-iHT}\lvert C_+\rangle\rvert^2$ (exponentielle exacte, recherche bornée dans $[0{,}3,\,1{,}7]\,\varepsilon_Z^{th}$).

## 8. Intégration temporelle de l'équation maîtresse

On résout $\dot\rho = \mathcal L\rho$ pour $t \in [0, T]$ avec $\rho(0) = \rho_0$ (matrice densité valide), sur une grille de sortie $0 = t_0 < t_1 < \dots < t_M$ strictement croissante (sinon `ConfigError`).

### 8.1 Référence exacte (`solver = "exact"`)

$\mathrm{vec}\,\rho(t_{i}) = e^{\mathcal L (t_{i}-t_{i-1})}\,\mathrm{vec}\,\rho(t_{i-1})$, avec $\mathcal L$ dense (§5) et l'exponentielle calculée par `scipy.linalg.expm` (Padé + scaling-squaring, précision ~ machine). Sur grille uniforme, le propagateur $P = e^{\mathcal L\Delta t}$ est calculé une seule fois. Seule erreur : arrondi, accumulé sur $M$ produits. Coût mémoire $O(N^4)$, temps $O(N^6)$ ; domaine : $N \lesssim 40$. C'est la **référence** contre laquelle tous les autres solveurs sont validés.

### 8.2 Runge–Kutta d'ordre 4 à pas fixe (`solver = "rk4"`)

Sous forme matricielle (coût $O(N^3)$ par évaluation, sans former $\mathcal L$) :

$$f(\rho) = -i\,(H_{\text{eff}}\rho - \rho H_{\text{eff}}^\dagger) + \sum_k L_k\rho L_k^\dagger,\qquad H_{\text{eff}} = H - \tfrac i2\sum_k L_k^\dagger L_k,$$

$k_1 = f(\rho)$, $k_2 = f(\rho + \tfrac h2 k_1)$, $k_3 = f(\rho + \tfrac h2 k_2)$, $k_4 = f(\rho + h k_3)$, $\rho \leftarrow \rho + \tfrac h6(k_1 + 2k_2 + 2k_3 + k_4)$.

- Chaque intervalle de sortie $[t_{i-1}, t_i]$ est découpé en $\lceil (t_i - t_{i-1})/h \rceil$ pas égaux : les instants de sortie sont atteints exactement.
- Erreur globale $O(h^4)$ (ordre mesuré par les tests). La trace est conservée **exactement** à l'arrondi près ($\mathrm{Tr}\,f(\rho) = 0$), l'hermiticité aussi ; la positivité ne l'est qu'à $O(h^5)$ près par pas.
- **Stabilité** : la région de stabilité absolue de RK4 contient l'intervalle $h\lambda \in [-2{,}78, 0]$ de l'axe réel. On majore le rayon spectral par $\rho(\mathcal L) \le \Lambda = 2\lVert H\rVert_2 + 2\sum_k \lVert L_k\rVert_2^2$ ; $h_0 = 2{,}5/\Lambda$ est donc toujours stable. Mesuré : $\Lambda/\rho(\mathcal L) \approx 2$ à $3{,}6$ (chat dissipatif $N=20$ : diverge à $4h_0$, stable à $2h_0$). Un pas imposé avec $h\Lambda > 2{,}78$ produit un avertissement ; une divergence éventuelle est détectée par les diagnostics (§6).
- **Précision, pas par défaut** : sur un problème raide (chat dissipatif, $\kappa_2 N^2 \gg$ taux lents), $h_0$ donne déjà $\sim 10^{-12}$ ; sur un problème non raide (oscillateur amorti), l'erreur à $h_0$ atteint $2\times10^{-7}$. Le pas par défaut est donc **calibré** : en partant de $h_0$, on estime l'erreur locale par doublement de pas depuis $\rho_0$, $e(h) \approx \lVert\Phi_h\rho_0 - \Phi_{h/2}^2\rho_0\rVert_{\max}/15$ (Richardson, ordre 4), et on divise $h$ par 2 jusqu'à $e(h)\,T/h \le \varepsilon_{\text{cible}}$ (défaut $10^{-9}$). Limite : l'estimation est faite sur $\rho_0$ seulement ; la comparaison à la référence exacte reste le contrôle de vérité (tests).
- **Positivité** : un état pur a $N-1$ valeurs propres nulles ; l'erreur de RK4 peut les rendre négatives de l'ordre de l'erreur globale, d'où une tolérance des diagnostics ($10^{-8}$) supérieure à $\varepsilon_{\text{cible}}$.

### 8.3 Observables suivies

$\langle O\rangle = \mathrm{Tr}(O\rho)$ pour : $n = a^\dagger a$ ; $\Pi$ ; $Z_L$, $X_L$ (§2, si $\alpha > 0$) ; pureté $\mathrm{Tr}\rho^2$.

### 8.4 État stationnaire

$\rho_\infty$ : vecteur du noyau de $\mathcal L$, obtenu en résolvant $\mathcal L\,\mathrm{vec}\rho = 0$ où une ligne est remplacée par la contrainte $\mathrm{Tr}\rho = 1$.

### 8.5 Solutions analytiques de validation

| Cas | Paramètres | Solution exacte |
|---|---|---|
| Oscillateur amorti | $\kappa_1$, $\rho_0 = \lvert\beta\rangle\langle\beta\rvert$ | $\rho(t) = \lvert\beta e^{-\kappa_1 t/2}\rangle\langle\cdot\rvert$, $\langle n\rangle = |\beta|^2 e^{-\kappa_1 t}$, $\langle\Pi\rangle = e^{-2|\beta|^2 e^{-\kappa_1 t}}$ |
| Bain thermique | $\kappa_1, n_{th}$ | $\langle n\rangle(t) = n_0 e^{-\kappa_1 t} + n_{th}(1 - e^{-\kappa_1 t})$ |
| Déphasage pur | $\kappa_\varphi$ | $\rho_{mn}(t) = \rho_{mn}(0)\,e^{-\kappa_\varphi (m-n)^2 t/2}$ |
| Chat de Kerr commandé | $K, \varepsilon_Z$, sans dissipation | évolution unitaire : pureté 1, $\lvert\langle C_-\rvert\rho(T)\lvert C_-\rangle\rvert$ = fidélité de la §7 |
| Spectre ↔ dynamique | chat dissipatif | $\langle Z_L\rangle(t) \propto e^{-\Gamma_X t}$ et $\langle\Pi\rangle(t) - \langle\Pi\rangle_\infty \propto e^{-\Gamma_Z t}$ aux temps longs, avec $\Gamma_{X,Z}$ de la §5 |

## 9. Trajectoires quantiques Monte-Carlo (`solver = "mcwf"`)

**Principe (dépliement en sauts).** L'équation de Lindblad est la moyenne d'un processus stochastique sur des états purs $\lvert\psi(t)\rangle$ : $\rho(t) = \mathbb E\big[\lvert\psi(t)\rangle\langle\psi(t)\rvert\big]$. Entre deux sauts, l'état non normalisé évolue sous le hamiltonien effectif non hermitien
$$i\,\frac{d}{dt}\lvert\tilde\psi\rangle = H_{\text{eff}}\lvert\tilde\psi\rangle,\qquad H_{\text{eff}} = H - \tfrac i2\sum_k L_k^\dagger L_k,$$
dont la norme décroît : $\frac{d}{dt}\lVert\tilde\psi\rVert^2 = -\sum_k \lVert L_k\tilde\psi\rVert^2 \le 0$.

**Algorithme (méthode du temps d'attente, sans erreur de pas de temps).**
1. Tirer $r \sim \mathcal U(0,1)$.
2. Propager $\lvert\tilde\psi\rangle$ exactement par $e^{-iH_{\text{eff}}\Delta t}$ d'un instant de sortie au suivant (propagateur calculé une fois si la grille est uniforme).
3. Si $\lVert\tilde\psi\rVert^2$ passe sous $r$ dans l'intervalle, localiser l'instant de saut $\tau$ par la méthode de Brent sur $s \mapsto \lVert e^{-iH_{\text{eff}}s}\tilde\psi\rVert^2 - r$ (fonction monotone, donc racine unique ; tolérance $10^{-12}$).
4. Au saut, choisir le canal $k$ avec probabilité $p_k = \lVert L_k\psi\rVert^2/\sum_j\lVert L_j\psi\rVert^2$, appliquer $\psi \leftarrow L_k\psi/\lVert L_k\psi\rVert$, retirer $r$ et reprendre en 2 depuis $\tau$.
5. Aux instants de sortie, mesurer $\langle O\rangle_\psi$ sur l'état normalisé.

La seule approximation est la précision de Brent sur $\tau$ : le processus est **exact en loi** et l'écart à Lindblad est purement statistique.

**État initial mixte.** Si $\rho_0 = \sum_j p_j\lvert\phi_j\rangle\langle\phi_j\rvert$ (diagonalisation), chaque trajectoire part de $\lvert\phi_j\rangle$ tiré avec probabilité $p_j$.

**Estimateurs.** Pour $M$ trajectoires : $\overline{O}(t) = \frac1M\sum_i \langle O\rangle_{\psi_i(t)}$, erreur type $\hat\sigma(t)/\sqrt M$ (écart type empirique). Par le TCL, $\lvert\overline O - \mathrm{Tr}(O\rho)\rvert = O(M^{-1/2})$. La pureté $\mathrm{Tr}\rho^2$ n'est pas linéaire en $\rho$ : elle n'est pas estimée par ce solveur.

**Comptage de sauts.** Le nombre moyen de sauts du canal $k$ dans $[0,T]$ vaut exactement $\mathbb E[N_k(T)] = \int_0^T \mathrm{Tr}\big(L_k^\dagger L_k\,\rho(t)\big)\,dt$ (pour la perte de photons, $\kappa_1(1+n_{th})\int\langle n\rangle dt$). Pour $\lvert 1\rangle$ sous perte pure, l'instant de l'unique saut suit une loi exponentielle de taux $\kappa_1$.

**Reproductibilité.** Une graine maître $s$ engendre `SeedSequence(s).spawn(M)` : la trajectoire $i$ a son propre générateur PCG64, indépendant de l'ordre d'exécution. Les résultats sont donc identiques bit à bit quel que soit le découpage en lots ou en processus (§10).

**Validation.** (i) Moyenne = référence exacte : écarts réduits $\lvert\overline O - O_{\text{ex}}\rvert/(\hat\sigma/\sqrt M) < 4{,}5$ en tout instant ; (ii) pente de l'erreur RMS en fonction de $M$ égale à $-1/2$ ; (iii) norme de chaque état = 1 ; (iv) même graine ⇒ mêmes résultats ; (v) comptage moyen de sauts et loi exponentielle (test de Kolmogorov–Smirnov).

## 10. Optimisations (phase 6)

Toute version optimisée est validée contre la référence de la même grandeur (tests `tests/test_optim.py`) ; les mesures sont produites par `catqubit bench`.

### 10.1 Liouvillien creux et action de l'exponentielle (`solver = "sparse"`)

$\mathcal L$ n'a que $O(N^2)$ éléments non nuls (les opérateurs $a$, $a^2$, $a^\dagger a$ sont à bande) contre $N^4$ pour sa forme dense. On l'assemble en format CSR (`scipy.sparse.kron`) et l'on calcule directement $e^{\mathcal L t}\mathrm{vec}\rho_0$ sur la grille de sortie par `scipy.sparse.linalg.expm_multiply` (algorithme d'Al-Mohy et Higham : série de Taylor tronquée avec mise à l'échelle, choix des paramètres garantissant la précision double). On ne forme jamais le propagateur dense : mémoire $O(N^2)$ au lieu de $O(N^4)$, coût $O(\mathrm{nnz}(\mathcal L)\cdot\lVert\mathcal L\rVert t)$ au lieu de $O(N^6)$. Erreur attendue : $\sim 10^{-13}$ relativement à la référence, sans erreur de pas contrôlée par l'utilisateur.

### 10.2 Spectre par itération inverse décalée

Les taux $\Gamma_X$, $\Gamma_Z$ sont les valeurs propres de plus petit module des secteurs de parité. Au lieu de la diagonalisation dense complète ($O(N^6)$, et précision absolue limitée à $\varepsilon\lVert\mathcal L\rVert \sim 10^{-12}$, ce qui rend $\Gamma_X \lesssim 10^{-9}$ imprécis, cf. phase 1), on factorise $\mathcal L_{\text{secteur}}$ creux (LU de SuperLU) et l'on applique Arnoldi à $\mathcal L^{-1}$ (`eigs(..., sigma=0)`), dont les valeurs propres dominantes sont les $1/\lambda$ des plus petites. La précision relative sur $\lambda$ est alors de l'ordre de $\varepsilon\,\kappa(\text{vecteur propre})$, et non plus $\varepsilon\lVert\mathcal L\rVert/|\lambda|$. Le secteur pair contient la valeur propre 0 exacte : on prend $\sigma = -10^{-6}\lVert\mathcal L\rVert_1$ (conditionnement $\sim 10^6$ ; un décalage plus petit, $10^{-11}$, dégradait $\Gamma_Z$ à $10^{-7}$ près, mesuré) et l'on écarte la valeur propre de module $< 10^{-12}\lVert\mathcal L\rVert_1$. Le secteur impair est inversible : $\sigma = 0$.

**Mesure (phase 6).** Pour $|\alpha|^2 = 6$, $\kappa_1/\kappa_2 = 10^{-2}$ : $\Gamma_Z$ identique au dense à $10^{-11}$ ; $\Gamma_X$ creux $= 6{,}9744\times10^{-10}$, stable à $5\times10^{-6}$ près entre $N = 40$, $50$, $60$ (résidu $\lVert\mathcal L v - \lambda v\rVert \approx 2\times10^{-14}$), alors que la diagonalisation dense donne $6{,}962\times10^{-10}$ : elle est fausse de $0{,}18\,\%$ à cause de son plancher absolu $\varepsilon\lVert\mathcal L\rVert$.

### 10.3 Trajectoires en parallèle

Les trajectoires sont indépendantes : elles sont réparties en lots sur `n_jobs` processus (`concurrent.futures`, contexte *spawn*, sans état partagé). Chaque trajectoire garde son générateur `SeedSequence(seed).spawn(M)[i]` (§9), donc le résultat est **identique bit à bit** au calcul séquentiel, quel que soit `n_jobs`.

**BLAS mono-thread.** Une trajectoire ne manipule que des matrices $N\times N$ et des vecteurs : trop petits pour qu'OpenBLAS amortisse ses threads. Le calcul séquentiel est donc exécuté sous `threadpoolctl.threadpool_limits(1)`, et les processus fils démarrent avec `OPENBLAS_NUM_THREADS=1` (et équivalents). Mesuré à $N = 80$ (100 trajectoires, 4 cœurs) : 188 s avec les threads BLAS par défaut, 6 s en mono-thread. L'arithmétique est ainsi la même en séquentiel et en parallèle, ce qui garantit l'identité bit à bit.

### 10.4 Ce qui n'est pas optimisé, et pourquoi

RK4 est explicite : son pas est borné par la stabilité, $h \lesssim 2{,}8/\rho(\mathcal L)$ avec $\rho(\mathcal L) \approx \kappa_2 N^2$ pour la dissipation à deux photons. Le nombre de pas croît donc en $N^2 t$ quel que soit le coût d'une évaluation. Pour un problème raide, le bon outil est `sparse` (§10.1), qui n'a pas de condition de stabilité. RK4 reste le solveur de référence d'ordre connu et le seul sans assemblage du liouvillien.


