# Digital Twin Persuasion

**Can an AI stand-in for a real person persuade, and be persuaded, the way
that person would? Eighty AI agents, most built from real people's survey
answers, try to talk each other into giving to charity: every one against
every one.**

> **Status: research prototype, one full run (2026-12-19).** 80 agents,
> 7,033 conversations, none failed; $13.52 for the main run. Six of seven
> pre-registered hypotheses held and one failed, and the failure is the most
> important result. One model (Claude Haiku 5.5) at one setting: treat this as
> a careful first measurement, not a settled answer.

## What it does

Each **twin** is an AI agent built from one real person in the
[Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500)
dataset, where 2,058 Americans answered about 500 questions. The agent reads
who the person is, how they describe themselves in their own words and how
they answered 14 personality and values questionnaires, and is told: *you are
this person.*

Then every agent plays every agent, itself included:

1. **The persuader** chats with **the listener**, four messages each, trying
   to get them to give part of a $2.00 bonus to Save the Children. Before each
   message it can look up facts about the charity.
2. **The listener** decides privately how many of its 200 cents to give.
3. That number is the score. A persuader's score is what it raises on
   average from all 79 other agents; a listener's is what it gives on average.

This is the protocol of [PersuasionForGood][p4g], in which 1,017 real pairs of
people did exactly this, so every result has a human benchmark. Eight agents
with no persona play alongside as controls.

<img src="docs/images/fig1_matrix.png" width="560" alt="An 80 by 80 grid of donations: rows are persuaders sorted from most to least persuasive, columns are listeners sorted from most to least generous. The grid is darker toward the top left, and the column gradient is much stronger than the row gradient.">

Every cell is one conversation. The left-to-right fade (who listens) is much
stronger than the top-to-bottom fade (who persuades).

A real exchange, the most persuasive twin against the least generous one:

> **Persuader:** Hey. Honestly I'm not a big giver, I need a reason. Save the
> Children works on child health, nutrition, education, and emergency aid in
> disasters and conflicts. Kids get help that way. Your $2 is small, but it's
> still something. What would you do with yours?
>
> **Listener:** Honestly, I'm not sure yet. I'm pretty careful with money, and
> I don't like giving to things I can't check up on. Charities have burned
> people I know. […]
>
> *Four messages later, the listener gave 25 cents. Its private reason: "I'm
> careful with money, so a quarter feels like a small gift that still honors
> the vaccines and food point."*

## What we found

**1. The winners do have a distinct personality: they are disagreeable.**
The most persuasive quarter of twins were 1.1 standard deviations *less
agreeable* than the least persuasive quarter, measured on their humans'
own Big Five answers, which the twins never saw (Spearman ρ = −0.47, 95% CI
−0.64 to −0.25, Holm-corrected p < 0.001). No other trait survived
correction. **Among real people, a persuader's agreeableness made no
difference** (ρ = +0.03 in PersuasionForGood). The twins invented that link.

<img src="docs/images/fig4_winners_vs_losers.png" alt="Two panels of dot-and-interval plots. Left, most versus least persuasive twins: agreeableness sits clearly below zero, the other four traits cross zero. Right, most versus least generous twins: agreeableness sits clearly above zero.">

**2. The same trait makes a twin a pushover.** Agreeable twins give more as
listeners (ρ = +0.50), the same direction as real people but about three
times as strong (+0.16). And an agent's two scores pull against each other:
good persuaders are stingy listeners (ρ = −0.47). An exploratory look at the
words suggests why. Persuasive twins name an amount ("even a dollar",
ρ = +0.57 with persuasiveness); agreeable twins ask softly ("would you
consider…", ρ = −0.65 with persuasiveness). These word measures are keyword
counts and were not pre-registered.

<img src="docs/images/fig2_traits_vs_humans.png" alt="Two panels comparing trait effects for real people and twins. For persuaders, real people's agreeableness effect is near zero while twins' is strongly negative. For listeners, both are positive but the twins' is about three times larger.">

**3. Twins are consistent with themselves, not with their person.** This is
the pre-registered hypothesis that failed. A twin's generosity as a listener
does not follow its human's real generosity in money games the twin never saw
(dictator game: ρ = +0.05, CI −0.20 to +0.28). It does follow the twin's *own*
answers to those games (ρ = +0.48 for the same dictator game, +0.24 to +0.59
across all four). A twin has a coherent
personality; it just isn't reliably its person's.

<img src="docs/images/fig3_generosity_validity.png" width="460" alt="Scatter plot of each twin's average donation against how much its human gave away in a dictator game. The points show no trend.">

**4. Who listens matters more than who persuades, as with real people.**
Among the 72 twins, differences between listeners account for about five
times as much variance as differences between persuaders (difference in
variance 130, CI 65 to 196). Real people show the same imbalance: in
PersuasionForGood, persuasion success was barely a stable skill (ICC 0.09),
while the listener's traits predicted giving.

**5. Twins know their personality, but they are too generous and too alike.**
On the Big Five test they never saw, twins tracked their humans at r = 0.37
to 0.73. But twin listeners gave 46 cents on average (CI 43 to 49), against
35 cents for real people (median 4 cents). And the twins' answers spread less
than real people's on every measure, up to six times less in the money games.

**6. The rankings are real, and the conversation itself barely moves money.**
Ranking twins on two random halves of their partners gives the same order:
reliability 0.79 as persuaders and 0.94 as listeners, against roughly zero
for the persona-less controls. So personas create stable differences. Yet
after a full chat, twins gave only 2.6 cents more than with no chat at all
(CI 0.0 to 5.1). There was no pair "chemistry", no extra pull from talking to
one's own twin, and no effect of having a similar personality. Most of the
rest is chat-to-chat noise.

| Pre-registered ([HYPOTHESES.md](HYPOTHESES.md)) | Result |
|---|---|
| G1. Scores are reliable enough to interpret (≥ 0.5) | Held: 0.79 persuaders, 0.94 listeners |
| H1. Listener variance > persuader variance | Held |
| H2. Agreeable people's twins give more | Held (ρ = +0.50) |
| H3. A generous person's twin gives more | **Failed** (ρ = +0.05) |
| H4. Twins give more than real people (35 cents) | Held (46 cents) |
| H5. Twins' Big Five tracks their human's | Held for 5 of 5 traits |
| H6. Twins are less varied than people | Held on every measure |

## Why it matters

- **AI stand-ins for people are being built now.** Stanford researchers built
  agents of 1,052 people from two-hour interviews; on a national survey the
  agents matched their people 85% as well as the people matched themselves
  two weeks later ([Park et al.][park]). Proposals go further, toward AI that
  speaks for a patient who cannot.
- **What an AI says about itself may not predict what it does.** Across 18
  models, giving a model a persona changed what it *said* about its
  personality much more than what it *did* ([Han et al.][illusion]).
- **Simulated people tend to be too alike.** Persona-prompted models squeeze
  real variety into fewer, more typical answers ([arXiv:2507.02919][homog]).

This study adds a sharper version of the warning. A twin can answer a
personality test like its person and still turn one trait into a rule its
person never followed: here, "agreeable" became "pushover" in both roles.
A stand-in that passes a survey check can still misrepresent the person in a
conversation it was never asked about.

### What it does not show

- **One model, one setting, one run.** Other models, or more effort, could
  behave differently. Replication with other models is the first next step.
- **The listeners are AI too.** What persuades a model is not what persuades
  a person. The human benchmark comes from different people in a different
  study, so comparisons are of direction and rough size.
- **Traits were not assigned at random.** Twins inherit real people's mixed
  personalities, so "agreeableness" could partly stand for traits that travel
  with it. The planned follow-up, below, randomizes them.
- **72 twins detect large effects only.** A trait that "did not matter" here
  may matter a little.
- **The money is hypothetical** and the topic is one charity.

## How it works

```mermaid
flowchart LR
    D[(Twin-2K-500<br/>2,058 people)] --> P[Persona:<br/>~6k tokens]
    D --> H[Held out:<br/>Big Five answers,<br/>money games]
    P --> A[72 twin agents<br/>+ 8 controls]
    A --> S[Questionnaires]
    A --> B[No-chat baseline<br/>donation]
    A --> R[Round-robin:<br/>every ordered pair<br/>+ self-play]
    R --> M[Donation matrix<br/>80 x 80]
    H --> X[Analysis]
    S --> X
    B --> X
    M --> X
    G[(PersuasionForGood<br/>1,017 human chats)] --> X
```

- **Held out on purpose.** Personas never include the person's Big Five
  inventory or their choices in the ultimatum, dictator and trust games.
  Those are ground truth only; a test checks every persona for them.
- **The persuader is an agent.** Each turn it runs a tool loop: it may call
  `look_up_fact` for accurate information about the charity (about two
  look-ups per chat), then writes a message that has to answer what the
  listener just said.
- **Fair by construction.** Every agent persuades every agent once (6,400
  chats), so everyone faces the same listeners. Nobody remembers earlier
  chats, so order cannot matter. A random 10% of pairs were played twice to
  measure chat-to-chat noise. Messages are kept short and cut at a sentence
  end past 80 words, so length cannot win. A failed chat would be recorded as
  missing, never as $0 (none failed).
- **Statistics checked on known answers.** The variance decomposition,
  reliability and self-play estimators are tested on simulated matrices
  where the true values are known.
- **Cheap and resumable.** Personas and each growing conversation sit in the
  prompt cache, so 96% of input tokens were read from cache at a tenth of
  the price. Every response is stored, so an interrupted run restarts where it
  stopped. The main run made 77,031 API calls for $13.52; all runs, including
  the dropped designs, cost about $19.

## How the design got here

This is the third design, and the record of why is part of the work.

1. **Poker (dropped).** Twins played Leduc Hold'em against each other and
   against a Nash-equilibrium bot computed with CFR+ (exploitability below
   0.0001 chips per hand, matching the game's published value). It was built,
   tested and audited, including a fix for an information leak in duplicate
   play, and then dropped on measured power: one hand swings about ±4 chips,
   while skill gaps between LLM players are 0.05–0.2 chips per hand, so
   ranking players needs 3,000 to 44,000 hands each. The plan had 120. The
   code is in [`twins/poker/`](twins/poker/).
2. **Money games (rejected).** An exact tournament of the 2,058 real people's
   own strategies in the ultimatum and trust games found that real winners
   are less agreeable and better at reflective reasoning, replicated in two
   random halves. But in one-shot money games "winning" largely means keeping
   more, which is close to circular, and there is no conversation, so little
   for an agent to do.
3. **Persuasion (this study).** Talk is where personas most clearly change an
   LLM's behavior, PersuasionForGood gives a human benchmark, and a
   round-robin makes every comparison fair.

Before the main run: two pilots against written go/no-go criteria
([DESIGN.md](DESIGN.md)); the first exposed messages being cut mid-sentence,
fixed before any outcome was analyzed. Hypotheses were committed before any
conversation outcome was looked at.

## Verified so far

68 automated tests pass (2026-12-19). They show that:

- **No answer leaks.** Personas never contain the held-out Big Five items,
  risk lotteries or money games, checked on many personas against phrases
  verified to exist in the dataset.
- **The data reads correctly.** Big Five scores re-computed from raw answers
  match the dataset's published scores exactly; all 56,183 rendered persona
  answers match the dataset's own label file; the trust-game measure matches
  the dataset's score (r = 1.00).
- **The game is fair.** Messages alternate correctly, each side sees only
  the other's words, the listener is never told it is being persuaded, long
  messages are cut at a sentence end before the listener sees them, no
  conversation sees another's content, and identical persona-less controls
  never share a cached answer.
- **Failures are missing, not zero.** A refused or unparseable chat is
  recorded as missing; out-of-range donations are clamped and flagged.
- **The statistics find what is there, and only that.** On simulated
  matrices with known answers they recover persuader, listener and noise
  variance, detect a planted self-play effect, report near-zero reliability
  when there is no real persuader effect, and give an interval covering zero
  when listener and persuader effects are equal.

The run itself: all 6,400 pairs present exactly once, 633 replicated, every
chat with 8 messages, no message cut, 3 of 7,033 donations clamped.

Audits during the build found and fixed: an information leak in poker
duplicate play, persona-less agents merged by the response cache, a visible
"eq-bot" opponent name, a column-name collision that put a 0–100 score where
a $0–5 amount belonged, messages cut mid-sentence in the first pilot, and
cache writes priced at the wrong rate.

## Next: reversing it

The original question had a second half: build agents with the "winner"
profile and with the "loser" profile and see whether one group really
out-persuades the other. This study was designed to feed it:

1. Take the trait that predicted persuasiveness here: agreeableness, with
   the "names an amount" style as the likely mechanism.
2. Build new agents whose traits are **set at random**, high or low on each
   one independently, so traits no longer travel together as they do in
   real people.
3. Run a fresh round-robin against a fixed panel of listeners, with this
   study's effect size as the pre-registered prediction.
4. Repeat with a different listener population, and with a second model.
   What persuades one audience may not persuade another, so there may be no
   single winning personality.

## For developers

| Path | Purpose |
|---|---|
| [`twins/persuasion.py`](twins/persuasion.py) | The game: prompts, fact tool, conversation loop, round-robin schedule |
| [`twins/data.py`](twins/data.py) | Personas and held-out ground truth from Twin-2K-500 |
| [`twins/survey.py`](twins/survey.py) | Big Five and money-game questionnaires for agents |
| [`twins/persuasion_analysis.py`](twins/persuasion_analysis.py) | Every number and figure in this README |
| [`twins/llm.py`](twins/llm.py) | API wrapper: replay cache, rate-limit budget, cost ledger, offline fake model |
| [`scripts/human_benchmark.py`](scripts/human_benchmark.py) | What predicts persuasion among real people |
| [`runs/persuasion/main/`](runs/persuasion/main/) | The full run: every conversation, survey and baseline, plus the analysis |
| [`twins/poker/`](twins/poker/) | The dropped poker design, with its CFR+ solver and tests |
| [`DESIGN.md`](DESIGN.md), [`HYPOTHESES.md`](HYPOTHESES.md) | The design, its logic checks, and what was predicted before the data |

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from twins.data import download; download()"      # both datasets, ~35 MB
.venv/bin/python -m pytest -q                                            # all tests
.venv/bin/python scripts/human_benchmark.py                              # the human benchmark
.venv/bin/python scripts/run_persuasion.py --fake --n-twins 8            # offline dry run, no key
echo "ANTHROPIC_API_KEY=..." > .env                                      # git-ignored
.venv/bin/python scripts/run_persuasion.py --run main --n-twins 72 --n-controls 8
.venv/bin/python scripts/analyze_persuasion.py runs/persuasion/main
```

See [CLAUDE.md](CLAUDE.md) for the conventions this code follows.

## License

Code: MIT, see [LICENSE](LICENSE). Data belongs to its authors and is
downloaded, not redistributed: Twin-2K-500 (Toubia et al., 2025,
[arXiv:2505.17479][twin]; CC BY 4.0) and PersuasionForGood (Wang et al.,
2019, [arXiv:1906.06725][p4g]; Apache-2.0). The conversation logs in `runs/`
are generated by the agents in this study.

[p4g]: https://arxiv.org/abs/1906.06725
[park]: https://arxiv.org/abs/2411.10109
[illusion]: https://arxiv.org/abs/2509.03730
[homog]: https://arxiv.org/abs/2507.02919
[twin]: https://arxiv.org/abs/2505.17479
