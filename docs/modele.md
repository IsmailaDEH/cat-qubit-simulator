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

---

*Les sections 8 (intégration temporelle), 9 (trajectoires quantiques) et 10 (optimisations) sont ajoutées au début des phases correspondantes.*
