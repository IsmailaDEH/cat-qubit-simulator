<div align="center">

# 🐈 Simulateur de qubit de chat bosonique

**États chats · fonction de Wigner exacte · porte Z sur un chat de Kerr · protection exponentielle contre les bit-flips**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![tests](https://github.com/IsmailaDEH/cat-qubit-simulator/actions/workflows/tests.yml/badge.svg)

</div>

Un qubit de chat encode l'information dans deux états cohérents |±α⟩ d'un oscillateur (une cavité micro-onde). Plus α est grand, plus les deux états sont éloignés et plus les **bit-flips** sont rares ; seuls les **phase-flips** restent à corriger. C'est l'architecture développée notamment par Alice & Bob. Ce dépôt simule les trois briques de base de cette architecture et vérifie chaque résultat contre la théorie.

<p align="center"><img src="figures/01_wigner_chats.png" width="95%"></p>

## 📈 Résultats

| Brique | Ce qui est calculé | Résultat | Validation |
|---|---|---|---|
| États chats | Fonction de Wigner par récurrence de Laguerre | ∫W = 1 à 10⁻¹³ ; W(0,0) = +1/π pour \|C+⟩ | Écart < 10⁻¹⁰ avec ⟨D Π D†⟩/π calculé par force brute |
| Porte Z (chat de Kerr) | Calibration de l'amplitude ε_Z de la commande | Fidélité 99,91 % (α = 2) à 99,98 % (α = 3) | ε_Z = π/(4αT) retrouvé à 0,03 % près pour α ≥ 2 |
| Chat dissipatif | Spectre du liouvillien, secteurs de parité | Temps de bit-flip × 5,6 × 10⁵ entre \|α\|² = 1 et 6 | Γ_Z = 2κ₁\|α\|² à 0,1 % ; ln Γ_X de pente −2,5 en \|α\|² |

<p align="center"><img src="figures/04_bitflip_vs_phaseflip.png" width="60%"></p>

## 🧪 Physique et méthodes

**États et Wigner.** Les états cohérents sont construits à partir de leurs coefficients de Fock exacts, c_n = e^(−|α|²/2) αⁿ/√(n!), et non par exponentielle de matrice tronquée. La troncature N est choisie automatiquement pour que le poids perdu soit inférieur à 10⁻¹². La fonction de Wigner est calculée par la récurrence sur les éléments |m⟩⟨n| (polynômes de Laguerre). Le calcul est exact pour l'état tronqué et coûte O(N²) par point, au lieu d'une exponentielle de matrice N × N par point.

**Porte Z.** Le chat de Kerr H = −K a†²a² + ε₂(a†² + a²), avec ε₂ = Kα², a pour états propres dégénérés |±α⟩. Une commande ε_Z(a + a†) agit dans ce sous-espace comme 2αε_Z Z_L. La rotation |C+⟩ → |C−⟩ demande donc 2αε_Z T = π/2. La calibration numérique (recherche bornée sur ε_Z) retrouve cette valeur. Pour α petit, le gap ≈ 4Kα² devient comparable à la commande : l'état fuit hors du qubit et la fidélité chute (84 % à α = 1).

<p align="center"><img src="figures/02_calibration_porte_z.png" width="90%"></p>

**Chat dissipatif.** La dissipation à deux photons L₂ = √κ₂(a² − α²) stabilise |±α⟩. On ajoute la perte d'un photon L₁ = √κ₁ a et un déphasage optionnel L_φ = √κ_φ a†a. Le liouvillien commute avec ρ ↦ ΠρΠ : on le diagonalise séparément dans les secteurs de parité.
- Secteur pair → Γ_Z, décroissance de la parité (|C+⟩ ↔ |C−⟩). Chaque photon perdu inverse la parité, d'où Γ_Z ≈ 2κ₁|α|².
- Secteur impair → Γ_X, décroissance des cohérences |C+⟩⟨C−| (bit-flip |+α⟩ ↔ |−α⟩). Γ_X est exponentiellement supprimé : la pente mesurée de ln Γ_X entre |α|² = 2 et 6 vaut −2,5, contre −2 pour la loi asymptotique e^(−2|α|²) à κ₁/κ₂ fini.

## 🖥 Application interactive

```bash
pip install -r requirements.txt
streamlit run app.py
```

Trois onglets : Wigner de |C±⟩ en fonction de α, calibration de la porte Z (durée réglable, comparaison à la théorie, alerte si la fuite domine), temps de bit-flip et de phase-flip en fonction de κ₁ et κ_φ.

## 📁 Organisation

```
cat-qubit-simulator/
├── catqubit/physics.py   # moteur : états, Wigner, chat de Kerr, liouvillien
├── app.py                # interface Streamlit
├── analyse.py            # régénère figures/ et resultats.json (~15 s)
├── tests/                # 16 tests pytest (tournent sur GitHub Actions)
└── figures/
```

```bash
python -m pytest -q     # 16 tests
python analyse.py       # figures + resultats.json
```

## 📚 Références

- M. Mirrahimi *et al.*, « Dynamically protected cat-qubits », *New J. Phys.* **16**, 045014 (2014).
- R. Lescanne *et al.*, « Exponential suppression of bit-flips in a qubit encoded in an oscillator », *Nat. Phys.* **16**, 509 (2020).
- A. Grimm *et al.*, « Stabilization and operation of a Kerr-cat qubit », *Nature* **584**, 205 (2020).

---

<div align="center"><sub>Ismaila AMADOU DEH · M2 Théories Quantiques (QAT), Université de Tours · <a href="https://github.com/IsmailaDEH/Ismaila">autres projets</a></sub></div>
