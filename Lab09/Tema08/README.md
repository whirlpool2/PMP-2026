# Tema 8, Inferență Bayesiană cu PyMC

Ambele modele folosesc `pm.sample(2000, tune=2000, chains=4, random_seed=42)`, adică 4 lanțuri x 2000 eșantioane = 8000 eșantioane a posteriori per model (plus 2000 de tuning per lanț). Toate HDI-urile sunt la 95%.

## Exercițiul 1 — Rate zilnice de conversie

Model: `K_i | p_i ~ Binomial(n_i, p_i)`, priori independenți `p_i ~ Beta(2, 2)`, `i = 1..7`. Ratele agregate sunt definite cu `pm.Deterministic`.

- **a/b)** Posterioarele `p_i` sunt centrate aproape de frecvențele `k_i/n_i`, dar ușor trase spre `0.5` de priorul `Beta(2,2)` (regularizare mai puternică acolo unde `n_i` e mic). Medii a posteriori și HDI 95%:

  | zi | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |----|----|----|----|----|----|----|----|
  | media | 0.115 | 0.137 | 0.143 | 0.075 | 0.132 | 0.123 | 0.149 |
  | frecvența | 0.100 | 0.125 | 0.133 | 0.056 | 0.125 | 0.109 | 0.138 |

  Rata medie simplă `p_mean ≈ 0.125`, HDI 95% `[0.104, 0.146]`.
- **c)** Toate mediile a posteriori sunt cu `+0.007 … +0.019` peste frecvențe (efect de regularizare al priorului spre `0.5`). `P(ziua 4 are cea mai mică rată | date) ≈ 0.75`: ziua 4 este cel mai probabil minimul, dar nu sigur, fiindcă posteriorul zilei 4 se suprapune cu cele ale zilelor 1 și 6.
- **d)** Rata ponderată `p_w ≈ 0.128`, HDI 95% `[0.108, 0.150]`, ușor peste `p_mean ≈ 0.125`. `p_mean` mediază aritmetic cele șapte `p_i`; `p_w` ponderează fiecare `p_i` cu `n_i`, deci zilele cu trafic mare (ziua 5, `n=200`) cântăresc mai mult. Fiind peste medie în zilele aglomerate, `p_w` iese mai mare și mai aproape de frecvența globală `Σk/Σn ≈ 0.117`.
- **e)** Pentru 150 de vizitatori noi la rata zilei 7 (`≈ 0.149`), numărul prezis de achiziții are media `≈ 22.3` (HDI 95% `[10, 34]`), iar `P(cel puțin 20 achiziții) ≈ 0.66`.
- **Opțional (conjugare):** mediile analitice `Beta(2+k_i, 2+n_i-k_i)` coincid cu cele MCMC la 3 zecimale, confirmând modelul.

## Exercițiul 2 — Detectarea schimbărilor de trafic

Model: `Y_t | λ, τ ~ Poisson(λ(t))` cu 5 regimuri și 4 momente de schimbare, `t = 1..1200` (minute de la 4:00). Priori: `τ_j ~ DiscreteUniform` în ferestre disjuncte de `±25` min în jurul minutelor 180, 240, 720, 900 (orele 7, 8, 16, 19) — ferestrele disjuncte forțează ordinea `τ_1<τ_2<τ_3<τ_4`. Rate `λ_j ~ Gamma(2, 0.2)` (formă–rată, medie 10, slab informativ, pozitiv, acoperă nivelurile plauzibile 2–28). Intensitatea `λ(t)` e construită cu `pm.math.switch` imbricat.

- **a/b)** Momentele de schimbare (modul marginal a posteriori):

  | τ | minut | oră |
  |----|----|----|
  | τ₁ (creștere) | 186 | 07:06 |
  | τ₂ (descreștere) | 253 | 08:13 |
  | τ₃ (creștere) | 722 | 16:02 |
  | τ₄ (descreștere) | 893 | 18:53 |

  Ratele pe cele cinci regimuri (medie, HDI 95%): `λ_1 ≈ 12.23 [11.75, 12.73]`, `λ_2 ≈ 17.93 [16.93, 19.00]`, `λ_3 ≈ 12.99 [12.67, 13.32]`, `λ_4 ≈ 14.75 [14.15, 15.34]`, `λ_5 ≈ 10.17 [9.83, 10.52]`. Nivelurile corespund vârfului de dimineață (`λ_2`), revenirii de peste zi (`λ_3`), vârfului de după-amiază (`λ_4`) și acalmiei de seară (`λ_5`).
- **c)** `P(λ_2>λ_1) = P(λ_3<λ_2) = P(λ_4>λ_3) = P(λ_5<λ_4) = 1.00`, iar probabilitatea comună ca toate cele patru schimbări să aibă sensul anticipat este `≈ 1.00`. Sensurile nu au fost impuse în model, ci au rezultat din date.
- **d)** Media a posteriori a lui `λ(t)` are cinci paliere clare, cu bandă HDI 95% îngustă (fiecare palier estimat din multe minute).
- **e)** `96.4%` dintre minute cad în intervalul predictiv de 95%, iar media predictivă urmează cele cinci paliere. Varianța observată (`16.9`) depășește moderat media (`12.7`), deci există o ușoară supradispersie față de ipoteza Poisson pură (`Var = λ`); modelul reproduce bine nivelul și forma traficului, dar pentru împrăștierea reziduală o binomială negativă ar fi o alternativă.
