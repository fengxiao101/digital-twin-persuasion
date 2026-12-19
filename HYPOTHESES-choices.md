# Pre-registration: the past-choices test

Written 2026-12-19, after the free checks below and **before any model call
for this test** (pilot included). Pilots are used only for the go/no-go
criteria at the end; any change they force is added as a dated amendment
before the full run. Anything analyzed later that is not listed here is
reported as exploratory.

## Why this test

The round-robin and the replay test agree: a twin built from questionnaires
matches its person's real behavior only weakly, and the ceiling check says
why. Questionnaires carry little of what separates one person's choices from
another's (r = 0.17 to 0.26 for the money games), while a person's choices in
*other* games carry much more (r = 0.40 to 0.58). This test asks: **if a twin
is shown what its person actually did, does it behave more like that person?**

## Design

- **People.** 600 Twin-2K participants drawn at random (seed 11) from the
  2,058 with complete answers. Not the round-robin's 72 on purpose; overlap
  is allowed by chance.
- **Leave one game out.** Of the three money games with another person
  (ultimatum: 7 questions; dictator: 1; trust: 6), each in turn is the
  target. The twin may be shown its person's real answers in the other two
  games, then plays the target game. Its answers give four held-out measures:
  dictator giving, ultimatum offer, trust sent, and share returned as trustee.
- **Conditions** (`twins/choices.py`), per person and target game:
  - `survey`: the round-robin persona (questionnaires, self-descriptions).
  - `survey_own`: the same plus the person's own answers in the other two games.
  - `survey_other`: the same plus *another* person's answers in those games
    (a seeded derangement). Controls for "any game answers make twins match".
  - `own_only`: the person's own answers in the other two games, nothing else.
  - `leak` (manipulation check, a random 20% of people): all three games
    shown, the target included. Twins should mostly reproduce it. Never
    reported as a result.
- **Donation.** The round-robin's charity donation, decided with no chat,
  under `survey`, `survey_own` and `survey_other`, with the dictator game held
  out, compared with the person's real dictator giving.
- **Model.** Claude Haiku 5.5, effort low, as in both earlier studies.
- **Outcome.** For each measure, Spearman's ρ across people between the
  twin's answer and the person's real answer. *Pooled* = the mean of the four.
  Intervals: 95% bootstrap resampling people. Failures are missing.

## What is already known (free checks, human data only)

| | Survey regression | Other-games regression |
|---|---|---|
| Dictator giving | 0.26 | 0.58 |
| Ultimatum offer | 0.17 | 0.40 |
| Trust sent | 0.22 | 0.42 |
| Share returned | 0.22 | 0.52 |

Power (`scripts/power_choices.py`, simulated twins built on the real people's
answers): with a true pooled gain of 0.10, 600 people detect it 96% of the
time; with no gain, the test claims one 2 to 4% of the time.

## Predictions

**C1 (main): own choices make twins match better.** Pooled ρ(`survey_own`) −
pooled ρ(`survey`) > 0, interval excluding zero. Expected size: at least
+0.10.

**C2: the gain is about the person.** Pooled ρ(`survey_own`) − pooled
ρ(`survey_other`) > 0, interval excluding zero.

**C3: the donation follows.** ρ(donation, real dictator giving) is higher
under `survey_own` than under `survey`, interval of the difference excluding
zero. (In the round-robin it was 0.05.)

**C4: less homogenized.** Twins' answers spread more like people's:
|1 − SD ratio| is smaller under `survey_own` than under `survey`, where the
SD ratio is the twins' SD over the people's, averaged over the measures.

**C5 (estimate, no direction predicted):** pooled ρ(`survey_own`) minus the
better of the two past-choice regressions, with its interval. Says whether a
twin uses the evidence as well as a regression does.

C1 to C4 are Holm-corrected as a family of four.

Exploratory, labeled so: `own_only` vs `survey_own` (do questionnaires add
anything once choices are known?); whether twins copy a shown answer more
than people's own cross-game consistency (ρ = 0.27 to 0.45) would justify.

## Go / no-go before the full run

Pilot: 40 people, every one in the manipulation check. Proceed only if:
(a) under 5% of records fail; (b) the manipulation check works, pooled
ρ(`leak`) ≥ 0.7, so twins demonstrably read the choices section; (c) the
projected full-run cost is under $25. If (b) fails, the persona's choices
section is fixed and the pilot re-run, with an amendment here, before any
full-run data exists.

## Known confounds

- CONFOUND: the `survey_own` persona is longer than `survey`. `survey_other`
  has the same length and structure, so C2 separates "more text" from "this
  person's evidence".
- CONFOUND: twins may copy a shown game mechanically (e.g. dictator = shown
  ultimatum offer). Copying a person's own past behavior is partly the point,
  but the exploratory copying check reports how far it goes.
- The games are hypothetical, as they were for the people.

## Amendment 1 (2026-12-19, after the pilots, before the full run)

- **Pilot 1** (40 people, all in the manipulation check): 0 of 720 records
  failed; the manipulation check worked (twins reproduced the shown answer
  in 160 of 160 cases, pooled ρ = 1.0); projected cost $18. Go.
- **Change, cost only:** the persona cache now uses the 5-minute lifetime
  instead of 1 hour (each persona variant is used at most four times), and each
  person's jobs run close together, in random order of people and of
  conditions within a person. What the model reads is unchanged.
- **Pilot 2** (20 other people, seed 12) confirmed it: 0 of 309 records
  failed, cost per call down by 39%. Projected full run: about $11.
- Pilot outcomes are not part of any result. No prediction, measure or
  analysis was changed.
