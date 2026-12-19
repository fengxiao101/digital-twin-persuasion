# Hypotheses for the persuasion round-robin

Committed on 2026-12-19, before any pilot conversation outcome had been looked
at. What had been seen: the human benchmark (`results/human_benchmark.json`),
and from the pilot only that surveys completed and that no-chat baseline
donations sit mostly at 40–50 cents (no ceiling). The design is in
[DESIGN.md](DESIGN.md). Results that go against these hypotheses are reported
as prominently as results that support them.

**Setup:** twins sampled with seed 7 from the 2,058 Twin-2K-500 participants,
plus persona-less controls; model `claude-haiku-5-5`, effort `low`; a full
round-robin of 1-vs-1 persuasion chats (self-pairs included), 10% of pairs
replicated, three no-chat baselines per listener. The number of agents is set
from the pilot's measured cost and recorded in the README.

## Gatekeeper

| # | Question | Rule |
|---|---|---|
| G1 | Are scores reliable? Split-half reliability (Spearman–Brown) of persuader scores and of listener scores among twins | A role's trait results are interpreted only if its reliability is at least 0.5 |

## Confirmatory

Directions come from the real-people benchmark (PersuasionForGood) and from
earlier findings that LLM personas compress human variety.

| # | Hypothesis | Test | Supported if |
|---|---|---|---|
| H1 | As in people, who listens matters more than who persuades | Listener vs persuader variance among twins | Listener variance > persuader variance |
| H2 | More agreeable people's twins give more | Spearman ρ, human-measured agreeableness vs listener score (humans: +0.16) | ρ > 0, CI above 0 |
| H3 | A generous person's twin gives more | Spearman ρ, human's held-out dictator giving vs listener score | ρ > 0, CI above 0 |
| H4 | Twins are more generous than people | Mean donation after a chat vs PersuasionForGood (35 cents) | Twin mean above 35 cents, CI above it |
| H5 | Twins know their personality (replication) | Pearson r, twin Big Five vs human Big Five | r > 0, CI above 0, for at least 4 of 5 traits |
| H6 | Twins are less varied than people | SD of twin answers vs SD of human answers (Big Five and money games) | Twin SD smaller for most measures |

## Exploratory (no direction predicted)

- E1. Which human traits predict a twin's persuasiveness? (humans:
  conscientiousness +0.12). Holm-corrected; top vs bottom quarter.
- E2. Do twins persuade their own twin more than predicted (self-play)?
- E3. Do similar personalities persuade each other more (pair effects vs
  Big Five distance, permutation test)?
- E4. Which message styles go with persuasiveness: length, questions, fact
  look-ups?
- E5. Do twins' own answers in the money games predict their donations
  (consistency with themselves) better than their human's answers do
  (consistency with the person)?
