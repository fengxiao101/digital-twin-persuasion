# Pre-registration: the replay test

Written 2026-12-19, after the free ceiling check (`scripts/ceiling.py`,
`results/ceiling.json`) and **before any replay conversation was run**. The
ceiling check uses only human data and is a design input, so it is stated
here. Anything analyzed later that is not listed here is reported as
exploratory.

## Why this test

The round-robin found that a listener twin's generosity in the chat did not
follow its human's real generosity (ρ = 0.05 against the dictator game). That
comparison has a flaw: the Twin-2K people never played the chat game, so it
compares two different tasks. PersuasionForGood (P4G) has the same task, done
by real people, with each person's own questionnaires and their real donation.
This test asks: **given only a real person's questionnaires, and the same
words their real persuader wrote, does a twin give the way that person gave?**

## Design

- **People.** Every P4G persuadee chat with a possible donation (≤ $2): 982
  chats, 747 people (113 of them in two or more chats).
- **Twin.** Built from that persuadee's demographics and questionnaire
  scores (Big Five, moral foundations, Schwartz values, decision style), each
  with its percentile among participants (`twins/p4g.py`). Never shown: the
  donation, the person's own messages.
- **Stimulus.** The real persuader's messages, in order, up to a leak-free
  cut: the script stops before any persuader message that follows a
  persuadee message about money, donating or charity, and stops after the
  persuader's first explicit ask (60% of scripts reach the ask). The twin
  replies to each message, then decides privately how many of its 200 cents
  to donate.
- **Control.** A persona-less agent reads the same scripts. It measures what
  the script alone (persuader quality, and anything the persuader's words
  echo about the real person) predicts.
- **Baseline.** Each twin also decides once with no chat.
- **Noise.** A seeded 10% of chats are run a second time for the twin.
- **Model.** Claude Haiku 5.5, effort low: the round-robin's model, so the two
  studies compare.
- **Outcome.** Cents donated; the human's is their recorded donation × 100.
  Failures are missing, never zero.

All intervals: 95% bootstrap resampling *people* (a person's chats stay
together). Correlations are Spearman's ρ across chats.

## What the ceiling check already shows (human data only)

| Benchmark | Value |
|---|---|
| Survey predictability: ridge from the persuadee's answers → donation | ρ = 0.19 |
| Same, adding the persuader's answers | ρ = 0.22 |
| Real people's consistency: one person's donations in two chats | ρ = 0.66 (113 people) |
| People needed to detect ρ = 0.19 | 221 |

So a perfect model of the person could reach about 0.66, while the
questionnaires alone carry about 0.19 in linear form. The test is powered
(982 chats) to detect a twin effect of about 0.1.

## Predictions

**R1 (main): the persona adds individual information.** The twin's donations
correlate with the humans' real donations more than the control's do:
ρ(twin) − ρ(control) > 0, interval excluding zero. Expected size: ρ(twin)
around 0.10–0.20.

**R2: twins do not beat the survey benchmark.** ρ(twin) is at or below the
ridge benchmark computed on the same chats (≈ 0.19). Tested as the interval
of ρ(twin) − ρ(ridge). This would mean the twin uses no more of the person
than a linear regression does.

**R3: twins are too alike and too generous.** The SD of twin donations is
smaller than the humans' SD, and the twins' median donation is higher than
the humans' median (4 cents).

**R4: twins get the direction of trait effects right but exaggerate them.**
Across the 23 traits, the twins' trait-donation correlations correlate
positively with the humans' (profile correlation > 0), and for agreeableness
and care, the two human traits with the clearest effect, the twin's ρ is
larger than the human's.

**R5: twins are more consistent than people.** Among the 113 people with two
or more chats, the twin's donations agree across that person's chats more
than the human's did (ρ first vs second chat > 0.66), because the persona
is identical and only the script changes.

Multiple comparisons: R1–R5 are five separate claims; their p-values are
reported Holm-adjusted as a family.

## Go / no-go before the full run

A pilot of 60 chats (twin and control) must show: under 5% failed chats,
under 5% clamped decisions, replies that read as answers to the script (read
5 by hand), and a projected cost under $10 for the full run. If any fails, the
game is fixed and the pilot re-run before any full-run data is collected.

## Known confounds

- CONFOUND: early persuader messages can answer the human's small talk
  ("Ugh yes it does!"), which the twin never said. Both twin and control see
  the same scripts, so this affects them equally.
- CONFOUND: scripts that stop before the ask give the twin less to react to;
  results are also reported for the 60% of chats whose script includes it
  (exploratory).
- P4G personas are short (questionnaire scores only); Twin-2K personas are
  far richer. A twin failing here may be data-limited, not model-limited:
  that is what the survey benchmark (R2) separates.
