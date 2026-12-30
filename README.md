# Holographic entropies of regions with null corners violate a static entropy inequality at every scale

**Arhan Canli** (Quantavane). Preprint, version 1.1, 30 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
Entropies of static holographic states obey

    I(A:D|E) ≤ I(A:D|BE) + I(A:D|CE) + I(B:C|E).

For regions at unequal times this fails, even in the vacuum dual to AdS₄. This was shown in December 2026, independently and at about the same time, in [an earlier paper](https://github.com/arhancanli/quantavane-hrt-entropy-cone-violation), by **H. Ennoura** ([arXiv:2612.41508](https://arxiv.org/abs/2612.41508)) and by **E. Root** ([repository](https://github.com/eli-root/rt-hrt-4d-counterexample)), see also **X.-X. Ju** and **E. Root** ([arXiv:2612.46673](https://arxiv.org/abs/2612.46673)), with thin lenses. Ennoura also shows that a scale invariant range of distances contributes a logarithm to the left side alone, so that the two sides can differ by any finite factor, and that many distant copies of the lenses give arbitrarily large values.

What happens if the displacements are as large as the distances? For corners everything can be computed. The folded slice with teeth along both null planes, and the limit of finer and finer alternating teeth, are due to **E. Root** ([repository](https://github.com/eli-root/rt-hrt-4d-counterexample)), there for a straight edge and teeth of small depth.

## The example
All five regions lie on the slice t = −|x| of the boundary ℝ^{1,2}, which consists of halves of two null planes. For y > 0 the teeth of B and C are cut out of E; for y < 0 the teeth of A and D are cut out of the rest. The size of the teeth is proportional to the distance r from the origin. On the average the edge of every union of E with some of A, B, C, D is a corner: two rays bent in two different null directions. It is characterized by one number w ≥ 0, and the extremal surface of this corner has the regulated area A(w) ln r. In units 4G = AdS radius = 1:

| regions | w | A(w) |
|---|---|---|
| E, BE, CE, and all that contain BCE | 0 | 0 |
| ABE, BDE, ACE, CDE | 1.7 | 0.2191315 |
| AE, DE, ABDE, ACDE | 3.4 | 0.3736646 |
| ADE | 6.8 | 0.5893970 |

With these areas the left side is 0.157932 per unit of ln r, the right side is 0.129197, and the difference is **0.0287**. Theorem 10 says that these are the coefficients of the entropies. The formula for A(w) is a pair of one-dimensional integrals, eq. (4) of the paper.

- **Theorem 1 (computer-assisted).** In the limit of fine teeth the difference of the two sides is at least 0.0287 per unit of ln r, for entropies in the maximin form.

The lower bounds use an explicit slice that is capped by the two null planes. The estimates are by hand, except for one inequality in two variables, which is checked with interval arithmetic.

- **Theorem 10.** Let each of A, B, C, D have teeth on both rays, and let the rays lean to either side. The edge of a region K has on the average two slopes, U_K on one ray and V_K on the other. The regions exist if w_K = U_K V_K > −4 for all sixteen K, and then S(K) = A(w_K) ln r to leading order in the limit of fine teeth. The proof is by hand: the exact corners themselves sweep out a spacelike slice. It gives a second proof of Theorem 1, and 0.0287357 is the exact limit.

## Further results
- **Theorem 3.** A(w) is a Pick function on ℂ without (−∞, −4]. So A′ > 0, A″ < 0, A‴ > 0, and so on.
- **Theorem 4.** The usual corner function of the entropy is γ(Ω) = ∫ ρ(λ) [cosh λ(π−Ω) − 1] dλ with ρ > 0. **H. Casini** and **M. Huerta** proposed the corresponding inequalities ([arXiv:1203.4007](https://arxiv.org/abs/1203.4007), Section 5.2), checked them numerically and left open whether such a representation is valid. **J. Chandra** ([arXiv:2608.28531](https://arxiv.org/abs/2608.28531)) found complete monotonicity of related functions numerically and conjectures a general origin.
- **Theorem 14 (computer-assisted).** For all corners of Theorem 10 the coefficients of ln r obey

      x_E ≤ (√x₁ + √x₂ + √x₃)² + I(B:C|E),

  where x_E, x₁, x₂, x₃ belong to I(A:D|K) with K = E, BE, CE, BCE. No constant can be improved. The computer checks two inequalities for one function of one variable (Lemma 15). For thin lenses this law is in [a companion paper](https://github.com/arhancanli/quantavane-entropy-cone-curved-boundary).
- **Proposition 20.** An explicit quantum state obeys strong subadditivity and monogamy and violates this law.

## What is not shown
- There is no explicit bound for the width of the teeth or for the constants. Extremal surfaces for teeth of finite width were computed in floating-point arithmetic only.
- The slice t = −|x| has null pieces. The step to strictly spacelike slices is not made here.
- Whether the law of Theorem 14 holds for all regions at unequal times is open. The theorem is about corners with fine teeth, at leading order in ln r, with E on one side, the purifier on the other side and A, B, C, D as teeth.
- The search for earlier work was limited; Section 1.6 of the paper says what was looked at. We make no claim of priority.

## Programs
Python 3.12 or newer.

    cd programs
    pip install numpy==2.5.4 scipy==1.18.1 python-flint==0.9.0
    ./run_and_check.sh python3 certificate.py

| program | what it does | arithmetic | time |
|---|---|---|---|
| `certificate.py` | the inequality for the slice (Lemma 9), the area and the loss, A(17/10), A(34/5) | intervals (Arb) | 10 s |
| `certificate_law.py` | the two inequalities of Lemma 15 for h = (wA′)′ | intervals (Arb) | 10 s |
| `slice_scan.py` | the same quantities, separately, from the area functional alone | floating point | 2 s |
| `corner.py` | the table above, numerical checks of Theorems 3 and 4 | floating point | 10 s |
| `spread.py` | test of Lemma 12: exact corners sweep out a spacelike slice, w > −4 | floating point | 1 min |
| `rootlaw.py` | random samples for the law of Theorem 14 | floating point | 20 s |
| `state.py` | the quantum state | exact | 2 s |
| `surfaces.py` | extremal surfaces with teeth of finite width, and with four single lenses | floating point | 2 min |

All programs except `surfaces.py` contain controls, wrong versions that they have to reject; `surfaces.py` is compared with the formula for straight rays. A run counts only if the line `RESULT ALL CHECKS PASSED` appears.

## Versions
- 1.1 (30 December 2026): Theorem 10 (the entropies of all corners with w_K > −4) and Theorem 14 (the law with all four parties on both rays) are added, with two programs. In version 1.0 the law was proved for A, D on one ray and B, C on the other, and the general case was called open. Theorem 1 is unchanged, with a second proof. Theorem 10 and Proposition 11 of version 1.0 are now Theorem 14 and Proposition 20.
- 1.0 (30 December 2026).

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the programs, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
