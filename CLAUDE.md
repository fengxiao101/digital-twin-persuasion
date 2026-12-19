# CLAUDE.md — Digital Twin Persuasion

Instructions for Claude Code working in this repository.

---

## 1. What this project is

**A study of whether LLM "digital twins" of real people carry their person's
personality into how they persuade and how they are persuaded.** Each twin is
an agent built from one real participant in the Twin-2K-500 dataset. In a full
round-robin, every agent tries to talk every other agent (and itself) into
donating part of a $2 bonus to Save the Children, the protocol of
PersuasionForGood, where 1,017 real pairs of people did the same thing. The
design and its logic checks are in `DESIGN.md`; read it before changing the
game or the analysis.

Questions, in order:

1. **Reliability.** Do persuaders (and listeners) rank the same on two random
   halves of their partners? Nothing below is interpreted without it.
2. **Where the variance lives.** Persuader vs listener vs pair vs noise.
3. **Winners vs losers.** Which human traits make a twin persuasive or
   generous, compared with the real-people benchmark
   (`scripts/human_benchmark.py`).
4. **Individual validity.** A listener twin's generosity against its human's
   real, held-out generosity in money games.

A second study, **the replay test** (`HYPOTHESES-replay.md`), asks the
individual-validity question where the ground truth is the same task: a twin
built from a real PersuasionForGood persuadee's questionnaires reads that
person's real persuader's messages, and its donation is compared with what
the person really gave. `scripts/ceiling.py` computes, from human data alone,
how much any twin could match (survey predictability, people's consistency
with themselves, power).

**The replay script cut is the integrity of that test.** A twin sees the
persuader's real messages only up to the first time the persuadee mentions
money, donating or charity, because later persuader messages answer it.
`tests/test_p4g.py` re-derives the cut independently. Never show a replay twin
the person's own messages or donation.

A third study, **the past-choices test** (`HYPOTHESES-choices.md`), shows a
twin its person's real answers in two of the three money games and scores the
third. **It is the one place a money game enters a persona, and only under
leave-one-game-out:** the target game never appears, except in the labelled
`leak` manipulation check, which is never reported as a result.
`tests/test_choices.py` checks every condition. The round-robin persona
(`Twin2K.persona`) still never contains any money game.

The planned follow-up, **not built yet**: build agents from the "persuasive"
and "unpersuasive" profiles with traits assigned at random and test, out of
sample, whether one group really persuades better.

**The held-out split is the integrity of the whole study.** Personas never
contain the person's Big Five inventory (QID25), risk lotteries (QID250-252)
or money games with another person (ultimatum, dictator, trust). Those are
ground truth only. `tests/test_data.py` proves it. Never add a held-out item
to a persona, and never show an agent its human's scores.

An earlier design used poker (Leduc Hold'em, solved with CFR+). It was built,
tested and dropped on a measured power problem; its code and tests live on the
`poker-archive` branch, not on main. Keep the docs honest that it existed.

---

## 2. Comments

The owner is learning agent engineering while building this. Comment for a
reader who is smart but doesn't yet know prompt caching, round-robin designs or
variance components.

**Concise, not exhaustive.** One or two lines that say what the code can't.
Longer explanations belong in `DESIGN.md` or the README with a pointer.

**Four rules**

1. **Explain why, never what.**
2. **Define each domain term on first use in a file** (split-half
   reliability, persuader effect, replay cache).
3. **Justify magic values where they're defined**, with units, and say what
   changes if they change.
4. **Tag the holes** so they're greppable:
   - `CONFOUND:` something that could explain a result other than our claim
   - `GOTCHA:` surprising API or dataset behavior
   - `TODO(followup):` deferred work for the randomized follow-up

---

## 3. Clean code

- One source of truth per concept: game rules and prompts in
  `twins/persuasion.py` (the replay test's own task and frame in
  `twins/replay.py`), survey prompts in `twins/survey.py`, PersuasionForGood
  data in `twins/p4g.py`, the past-choices conditions in `twins/choices.py`,
  shared statistics in `twins/stats.py`, study analyses in
  `twins/persuasion_analysis.py`, `twins/replay_analysis.py` and
  `twins/choices_analysis.py`.
- No copy-paste. Second occurrence of a pattern, extract it.
- Prefer obvious over short. Name intermediate values.
- Delete dead code and stale comments in passing.

---

## 4. Working agreements

**The API key is never read, printed, or committed.** It lives in `.env`
(git-ignored) and only the SDK reads it.

**Every model call goes through `twins/llm.py`.** That gives the replay cache
(an interrupted run resumes for free), the input-token budget that keeps the
run under the account's rate limit, and the cost ledger.

**No memory between conversations.** Agents are rebuilt for every
conversation from (persona, role). Carrying state across conversations would
make order matter and break the round-robin.

**Failures are missing, never zero.** A refused or unparseable conversation is
recorded with `cents = None`. Scoring it as $0 would make agents that trigger
refusals look unpersuasive.

**Every prompt carries the player id and conversation id.** Without them,
persona-less controls send identical requests and the replay cache merges
them into one answer (this happened once; there is a test).

**Keep the cached prefix byte-stable.** Tools and system prompt are fixed per
agent and role; per-turn content goes in messages.

**Determinism.** All randomness is seeded from ids (`random.Random(f"{seed}|...")`).
Never seed with Python's `hash()`, which is salted per process.

**Pre-registration.** `HYPOTHESES.md` and `DESIGN.md` are written before
results. Don't edit them after seeing results; add later analyses as
exploratory, labeled so.

**Report what happened.** If a run was cut short, a criterion failed or a
number is noisy, the README says so, with the Holm-corrected p-value next to
any correlation.

**Before spending money:** `pytest -q`, then the run script with `--fake`,
then a small pilot; read `cost.json` before a full run.

---

## 5. Layout

```
twins/data.py                 Twin-2K-500: personas, held-out ground truth, survey items
twins/persuasion.py           the game: prompts, fact tool, conversation loop, schedule
twins/survey.py               Big Five, risk lotteries and money games for agents
twins/persuasion_analysis.py  reliability, variance decomposition, traits, figures
twins/p4g.py                  PersuasionForGood: chats, replay personas, leak-free scripts
twins/replay.py               the replay test: scripted real persuader, twin replies, decision
twins/replay_analysis.py      replay test: match with real donations, R1-R5, figures
twins/choices.py              past-choices test: leave-one-game-out personas and conditions
twins/choices_analysis.py     past-choices test: C1-C5, regression benchmarks, figures
twins/stats.py                bootstrap (people-level too), correlations, Holm, ridge benchmark
twins/llm.py                  API wrapper: replay cache, token budget, cost ledger, fake model
scripts/human_benchmark.py    PersuasionForGood: what predicts persuasion in real people
scripts/ceiling.py            free checks: survey predictability, human consistency, power
scripts/run_persuasion.py     run the study       scripts/analyze_persuasion.py  analyze it
scripts/run_replay.py         run the replay test scripts/analyze_replay.py      analyze it
scripts/run_choices.py        run the choices test scripts/analyze_choices.py    analyze it
scripts/power_choices.py      power simulation for the choices test (run before it)
tests/                        data leakage, game logic, estimators on simulated data
runs/persuasion/<name>/       JSONL logs per run (conversations, surveys, baselines)
runs/replay/<name>/           JSONL logs per replay run (records.jsonl), analysis
runs/choices/<name>/          JSONL logs per past-choices run (records.jsonl), analysis
results/                      human benchmark, ceiling, regression predictions, power
```

- Python 3.12, four-space indent, type hints on public functions.
- `pytest -q` must pass before any commit.
