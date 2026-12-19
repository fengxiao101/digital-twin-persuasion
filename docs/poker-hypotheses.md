# Hypotheses for the poker study (dropped design, kept for the record)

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

## Amendment, 2026-12-19, before the main run

A 6-agent, 1-round pilot (`runs/pilot`, 4 twins + 2 controls) was run only to
check parsing, prompt caching and cost: 135 calls, $0.07, no illegal or
fallback actions, all survey items answered. It is too small to test any
hypothesis and is not analyzed.

Because the pilot showed the run is cheap, the main run uses more hands per
player than planned, to make the reliability check (G1) and the exam more
precise: **20 tournament rounds instead of 12** (120 duplicate hands per
player) and **15 exam deal pairs instead of 10** (30 hands against the
equilibrium bot). Everything else is unchanged.

## Amendment 2, 2026-12-19: restart after an audit

The first main run was stopped during the exam phase, before any tournament
round, when an audit of the pipeline found three bugs:

1. In duplicate matches the mirrored hand followed its twin in the same
   in-match log, so a player could read the earlier showdown and know the
   opponent's card. The two seatings now play in separate sessions.
2. Persona-less controls sent byte-identical requests, so the replay cache
   gave several of them one shared answer. Every prompt now carries the
   player's own id.
3. The exam opponent was visibly named "eq-bot". It is now a neutral id.

Disclosure: before the audit, I looked at the twins' pre-tournament survey
results from the stopped run (Big Five fidelity r = 0.40 to 0.67; risk
aversion r = -0.12). No hypothesis was changed. Those results prompted two
added checks that are reported as diagnostics, not as tests: a positive control
showing that explicit statements about gambling do move twins' lottery
answers, and a statistical ceiling showing that the persona data predict
human risk aversion only at r = 0.11 (Big Five: 0.62 to 0.85). The stopped
run's data are discarded; all reported results come from the restarted run.
