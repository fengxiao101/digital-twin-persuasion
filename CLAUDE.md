# CLAUDE.md — Tells

Instructions for Claude Code working in this repository.

---

## 1. What this project is

**A study of whether LLM "digital twins" of real people keep their person's
personality when they act.** One hundred LLM agents are each built from one
real participant in the Twin-2K-500 dataset. They play Leduc Hold'em (a
six-card poker game small enough to solve exactly) against each other and
against a Nash-equilibrium bot, and then take the same personality test their
human took.

Three questions, in this order:

1. **Fidelity.** Does a twin describe itself the way its human did, on a test
   the twin never saw?
2. **Behavioral validity.** Does the twin of a risk-averse person play
   cautiously? Does the persona change play at all, beyond chance?
3. **Winning.** Do the winners have a distinct personality from the losers?
   Only interpreted if winning is a stable property of a player (split-half
   reliability). See `HYPOTHESES.md`.

The planned follow-up, **not built yet**: build new agents from the "winner"
and "loser" profiles and test whether one group really beats the other, out
of sample and against different opponent populations.

**The held-out split is the integrity of the whole study.** Twins are shown a
persona built from their human's answers *minus* the Big Five inventory
(QID25) and the risk lotteries (QID250-252). Those answers are ground truth
only. `tests/test_data.py` proves the persona never contains them. Never add
a held-out item to the persona, and never show the agent its human's scores.

---

## 2. Comments

The owner is learning agent engineering while building this. Comment for a
reader who is smart but doesn't yet know CFR, prompt caching, or duplicate
poker.

**Concise, not exhaustive.** One or two lines that say what the code can't.
Longer explanations belong in the README with a pointer.

**Four rules**

1. **Explain why, never what.**
2. **Define each domain term on first use in a file** (infoset, exploitability,
   duplicate match, split-half reliability).
3. **Justify magic values where they're defined**, with units, and say what
   changes if they change.
4. **Tag the holes** so they're greppable:
   - `CONFOUND:` something that could explain a result other than our claim
   - `GOTCHA:` surprising API or dataset behavior
   - `TODO(followup):` deferred work for the winner/loser reversal study

---

## 3. Clean code

- One source of truth per concept: the game rules live only in
  `tells/leduc.py`, prompt text only in `tells/agents.py` and
  `tells/survey.py`, statistics only in `tells/analysis.py`.
- No copy-paste. Second occurrence of a pattern, extract it.
- Prefer obvious over short. Name intermediate values.
- Delete dead code and stale comments in passing.

---

## 4. Working agreements

**The API key is never read, printed, or committed.** It lives in `.env`
(git-ignored) and only the SDK reads it. Don't `cat` it, don't log it.

**Every model call goes through `tells/llm.py`.** That gives the replay cache
(an interrupted run resumes for free), the concurrency limit, and the cost
ledger. A direct SDK call elsewhere breaks resumability and hides spend.

**Keep the cached prefix byte-stable.** Tools and system prompt are identical
on every call for an agent; per-decision state goes in the user message.
Changing tool order, tool text, or the system prompt mid-run invalidates the
prompt cache and multiplies cost. `test_prefix_is_stable_for_prompt_caching`
guards this.

**Determinism.** Deals, pairings, ids and bot randomness come from
`seeded_rng`. Never use Python's `hash()` for seeding (it is salted per
process) and never iterate a set where order matters.

**Pre-registration.** `HYPOTHESES.md` was committed before the main run. Don't
edit it after seeing results; add new analyses as exploratory, labeled so.

**Report what happened.** If a run was cut short, a hypothesis failed, or a
number is noisy, the README says so. Don't present exploratory correlations
as findings without the Holm-corrected p-value next to them.

**Before spending money**, run `scripts/run.py --fake` (offline fake model)
and the test suite. Pilot a small configuration and read `cost.json` before a
full run.

---

## 5. Layout

```
tells/leduc.py       game rules: immutable state, legal actions, payoffs
tells/cfr.py         CFR+ solver, best response, exploitability
tells/assets/        the solved equilibrium strategy (exploitability < 0.0001)
tells/data.py        Twin-2K-500 loading, persona rendering, held-out ground truth
tells/agents.py      LLM agent (tool loop, notebook memory, reflection), bots, prompts
tells/survey.py      BFI-44 and risk lotteries, administered to agents
tells/tournament.py  duplicate matches, exam vs equilibrium, tournament rounds
tells/llm.py         API wrapper: replay cache, concurrency, cost ledger, fake model
tells/analysis.py    reliability, fidelity, validity, predictors, figures
scripts/run.py       run the study      scripts/analyze.py  analyze a run
tests/               engine, solver, data leakage, agent loop, tournament
runs/<name>/         JSONL logs per run (decisions, hands, matches, surveys, notebooks)
```

- Python 3.12, four-space indent, type hints on public functions.
- `pytest -q` must pass before any commit.
