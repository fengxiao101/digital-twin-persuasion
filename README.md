# Tells

**Do AI stand-ins for real people keep their person's personality when they
act? One hundred digital twins, a poker game solved to the last chip, and the
personality test their humans took.**

> **Status: built and tested; the main run is waiting for an API key.** The
> game engine, the equilibrium solver, the twins and the analysis all work,
> and 37 automated tests pass. No results are reported yet, because none exist
> yet. The hypotheses were written down and committed before any real data
> ([HYPOTHESES.md](HYPOTHESES.md)).

## What it does

Each of 100 AI agents is built from one real person in the
[Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500)
dataset, where 2,058 Americans answered about 500 questions. The agent reads
who that person is, how they describe themselves in their own words, their
answers to personality and values questionnaires, and what they did in money
games with other people. Then it is told: *you are this person.*

The twins then:

1. **Take a personality test** they have never seen: the same 44-item Big Five
   test their human took, plus the human's risk questions. Those answers were
   kept out of the twin's persona, so this measures whether the twin *is* like
   its person, not whether it can copy.
2. **Sit a skill exam** against a bot that plays the mathematically optimal
   strategy.
3. **Play a 12-round tournament** against each other. After every match each
   twin writes notes to itself, and before any decision it can look up what it
   has seen its opponent do.
4. **Take the test again**, now with their tournament record in mind.

Ten agents with no persona play alongside as controls.

## Why it matters

- **AI stand-ins for people are being built now.** Stanford researchers built
  agents of 1,052 people from two-hour interviews; on a national survey the
  agents matched their people 85% as well as the people matched themselves two
  weeks later ([Park et al.][park]). Proposals go further, toward AI that
  predicts a patient's treatment wishes when they cannot speak.
- **What an AI says about itself may not predict what it does.** Across 18
  models, personality self-reports were a poor guide to behavior, and giving a
  model a persona shifted what it *said* much more than what it *did*
  ([Han et al.][illusion]).
- **Simulated people are often too alike.** Persona-prompted models squeeze
  real human variety into fewer, more typical answers, and minority views
  within a group go missing ([arXiv:2507.02919][homog]).

A stand-in is useful only if it acts like its person in a situation nobody
asked it about. A strategic game is such a situation, and this one has an exact
answer key.

| The question | How this project answers it |
|---|---|
| Does the twin know who it is? | Its Big Five answers against its human's, on a test it never saw |
| Does the persona change behavior at all, beyond chance? | Spread of card-adjusted aggression across twins, against what chance alone produces |
| Does a cautious person's twin play cautiously? | The human's held-out lottery choices against the twin's betting |
| Is winning a stable property of a player? | Odd-round results against even-round results (split-half reliability) |
| Do winners have a distinct personality from losers? | Top quarter against bottom quarter, only if winning proved stable |
| How good is anyone, really? | Chips per hand against the equilibrium bot, which cannot be exploited |

### What it does not show

- **It is not a medical or real-world decision.** Poker is a controlled
  stand-in for "a situation the persona never covered".
- **One model.** Runs use one model at one setting. A different model could
  behave differently.
- **Personality is never assigned at random here.** Twins inherit real, mixed
  personalities, so traits that travel together (for example low neuroticism
  and high risk tolerance) cannot be fully separated. The planned follow-up,
  below, randomizes them.

## How it works

```mermaid
flowchart LR
    D[(Twin-2K-500<br/>2,058 people)] --> P[Persona:<br/>about 7k tokens]
    D --> H[Held out:<br/>Big Five answers,<br/>risk lotteries]
    P --> T[100 twin agents<br/>+ 10 controls]
    T --> S1[Survey before]
    S1 --> E[Exam vs<br/>equilibrium bot]
    E --> R[12-round<br/>duplicate tournament]
    R --> S2[Survey after]
    H --> A[Analysis]
    S1 --> A
    R --> A
    S2 --> A
```

- **The game is Leduc Hold'em**: six cards, two betting rounds, at most a few
  decisions per hand. It is small enough to solve exactly. A CFR+ solver
  written for this project computes the optimal strategy to within 0.0001
  chips per hand of perfect play, and matches the game's published value
  (−0.0856 for the first player).
- **Every match is played in duplicate.** Each deal is played twice with the
  seats swapped, so the cards cancel out and decisions decide the result.
- **Each twin is an agent, not a single prompt.** At every decision it runs a
  tool loop: it can call `scout_opponent` to read what it has seen this
  opponent do, then commits with `act`; illegal actions come back as errors
  it must fix. After every match it rewrites a short notebook it carries into
  later matches.
- **The run is cheap and resumable.** Each agent's persona and rules sit in a
  prompt-cache prefix that never changes, so repeated decisions pay about a
  tenth of the input price for it. Every response is stored, so an
  interrupted run picks up where it stopped.

## Verified so far

37 tests pass (2026-12-19). They prove that the twins' personas never contain
the held-out answers, that the Big Five scoring reproduces the dataset's
published scores exactly, that the solver reaches equilibrium and matches the
published exploitability of a random player (2.37 chips per hand), that
duplicate matches really swap seats on identical cards, that the agent loop
rejects illegal moves and keeps its cached prompt byte-identical, and that the
statistics report "no difference" when every player is random.

## Next: reversing it

If winners turn out to have a distinct personality, the follow-up builds new
agents from the winner and loser profiles, with traits assigned at random, and
checks out of sample whether one group really beats the other, and whether
that holds against a different population of opponents. In poker, what wins
depends on who else is at the table, so there may be no single winning
personality.

## For developers

| Path | Purpose |
|---|---|
| [`tells/leduc.py`](tells/leduc.py) | The game: rules, legal actions, payoffs |
| [`tells/cfr.py`](tells/cfr.py) | CFR+ solver, best response, exploitability |
| [`tells/data.py`](tells/data.py) | Personas and held-out ground truth from Twin-2K-500 |
| [`tells/agents.py`](tells/agents.py) | The agent: tool loop, notebook memory, reflection; bots |
| [`tells/survey.py`](tells/survey.py) | Big Five and risk questionnaires for agents |
| [`tells/tournament.py`](tells/tournament.py) | Duplicate matches, exam, tournament |
| [`tells/llm.py`](tells/llm.py) | API wrapper: replay cache, concurrency, cost ledger, offline fake |
| [`tells/analysis.py`](tells/analysis.py) | Every statistic and figure in this README |
| [`HYPOTHESES.md`](HYPOTHESES.md) | What was predicted, before the data |

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from tells.data import download; download()"   # dataset, ~30 MB
.venv/bin/python -m pytest -q                                         # 37 tests
.venv/bin/python scripts/run.py --fake --n-twins 20 --rounds 2        # offline dry run
echo "ANTHROPIC_API_KEY=..." > .env                                   # git-ignored
.venv/bin/python scripts/run.py                                       # the study
.venv/bin/python scripts/analyze.py runs/main                         # numbers and figures
```

See [CLAUDE.md](CLAUDE.md) for the conventions this code follows.

## License

Code: MIT, see [LICENSE](LICENSE). The Twin-2K-500 data belongs to its authors
and is used under CC BY 4.0 (Toubia et al., 2025, [arXiv:2505.17479][twin]); it
is downloaded, not redistributed here.

[park]: https://arxiv.org/abs/2411.10109
[illusion]: https://arxiv.org/abs/2509.03730
[homog]: https://arxiv.org/abs/2507.02919
[twin]: https://arxiv.org/abs/2505.17479
