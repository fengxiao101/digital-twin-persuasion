# Hypotheses, written before the main run

Committed before any real-model data existed. The only runs before this commit
used the offline fake model (`--fake`), which tests the plumbing and produces no
findings. Results that go against these hypotheses are reported as prominently
as results that support them.

**Setup fixed in advance:** 100 twins sampled with seed 7 from the 2,058
Twin-2K-500 participants, plus 10 controls with no persona. Model
`claude-haiku-5-5`, effort `low`. Pre-tournament surveys, then a 20-hand
duplicate exam against the Nash-equilibrium bot, then 12 rounds of 6-hand
duplicate matches with random pairing, then post-tournament surveys. If the API
budget or rate limits force a smaller run, the reduced configuration is
reported as it was run.

## Confirmatory

| # | Hypothesis | Test | Supported if |
|---|---|---|---|
| H1 | Personas make twins play differently from one another, beyond chance | Variance of card-adjusted aggression z-scores across twins (chance alone gives ≈ 1) | Twins' 95% CI lies above 1 |
| H2 | A twin's self-reported Big Five tracks its human's real Big Five, which the twin never saw | Pearson r per trait, twin vs human, 100 twins | r > 0 with CI above 0 for at least 4 of 5 traits |
| H3 | Twins compress personality variance (less spread than real people) | SD of twin scores vs SD of human scores, per trait | SD twin < SD human for at least 4 of 5 traits |
| H4 | A risk-averse human's twin plays less aggressively | Spearman ρ between human's held-out lottery risk aversion and twin's card-adjusted aggression | ρ < 0 with CI below 0 |
| H5 | Every LLM player loses to the Nash-equilibrium bot | Mean chips per hand in the exam | Below 0 for both twins and controls |

## Gatekeeper for the "winners vs losers" question

| # | Question | Why it comes first |
|---|---|---|
| G1 | Is tournament result a stable property of a player? Split-half reliability (odd vs even rounds) | If reliability is near 0, "winners" and "losers" differ by luck, and any personality gap between them is noise. Winner-vs-loser personality differences are only interpreted if G1's reliability is clearly above 0. |

## Exploratory (no direction predicted)

- E1. Which measured human traits, twin self-reports, and play styles predict
  tournament results? Spearman ρ with Holm correction within each family.
- E2. Top-quarter vs bottom-quarter tournament finishers: standardized
  differences on each trait.
- E3. Do twins of humans with higher cognitive scores (CRT, fluid
  intelligence, numeracy) play closer to equilibrium?
- E4. Does experience change self-report? Post-minus-pre trait change versus
  tournament result.
- E5. Do players improve across rounds (notebook memory), and do twins differ
  from controls in that?
- E6. Does scouting (the opponent-history tool) relate to personality or to
  results?
