# Digital Twin Persuasion

**Can an AI stand-in for a real person persuade, and be persuaded, the way
that person would? Eighty AI agents, most built from real people's survey
answers, try to talk each other into giving to charity: every one against
every one.**

> **Status: research prototype, two studies (2026-12-19).** The round-robin:
> 80 agents, 7,033 conversations, none failed, $13.52; six of seven
> pre-registered hypotheses held and one failed, and the failure is the most
> important result. A follow-up, the replay test, checks that failure against
> 982 real people's own chats and donations ($1.03). One model (Claude Haiku
> 5.5) at one setting: treat this as a careful first measurement, not a
> settled answer.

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

## Follow-up: does a twin give the way its person gave?

Finding 3 left a gap: the Twin-2K people never played the chat game, so a
twin's chat donation was compared with a *different* task, the dictator game.
Two follow-ups close it. Both were pre-registered in
[HYPOTHESES-replay.md](HYPOTHESES-replay.md) before any of their data existed.

**First, a free ceiling check: how much could any twin match?**
[`scripts/ceiling.py`](scripts/ceiling.py) uses human data only. A ridge
regression predicts each held-out behavior from the same survey answers a
persona contains (out of sample, people kept within folds):

| Held-out behavior | The survey predicts it at | Twins achieved |
|---|---|---|
| Big Five test | r = 0.63 to 0.86 | 0.37 to 0.73 |
| Money games (dictator, trust, ultimatum) | r = 0.17 to 0.26 | 0.17 to 0.29 (their own answers to the games) |
| PersuasionForGood donation | ρ = 0.19 | see the replay test |

When twins answer the money games directly, they are as accurate as a
regression on their persona: the information to do better is not in the
questionnaires. On the Big Five they fall short of what the persona holds.
And real people are far more consistent than their questionnaires explain:
in PersuasionForGood, the 113 people who chatted more than once gave
consistently across chats (ICC 0.66; first vs second chat ρ = 0.56), while
their questionnaires predict their giving at only 0.19.

**Then, the replay test: same person, same words.** For each of 982 real
PersuasionForGood chats, a twin is built from the real persuadee's
questionnaires (Big Five, moral foundations, values, decision style,
demographics). It reads the messages that person's real persuader wrote, one
at a time, replies to each, and then decides how much of its $2 to give. Its
donation is compared with what the person really gave. The script is cut
before anything that could leak the answer: a persuader message is shown only
if the person had not yet said anything about money, giving or charity,
because later messages answer it ("thank you for your $0.20!"). A
persona-less agent reads the same scripts as a control.

**7. Twins match their people slightly, at half what their survey allows.**
Across chats, twin donations rank with real donations at ρ = 0.09 (CI 0.01 to
0.17); the persona-less control on the same scripts gets −0.03. The twin's
edge, +0.12 (CI 0.02 to 0.21, p = 0.017), does not survive Holm correction
across the test's eight comparisons (p = 0.07). A plain regression on the
same answers does twice as well (0.19), and people match themselves at 0.56.
The conversation added nothing: deciding with no chat at all, twins matched
just as well (0.10).

<img src="docs/images/replay_fig1_match.png" alt="Dot-and-interval chart of how well four sources rank 982 chats like the real donations. Survey regression about 0.19, twin with no chat about 0.10, persona-less agent about minus 0.03, twin with the chat about 0.09. A dashed line far to the right marks real people's consistency with themselves, about 0.56.">

**8. Twins turn personality into a rule.** Among the same 747 people,
agreeable, caring and universalist twins gave much more (ρ = +0.53 to +0.59
with those traits), while those traits barely moved the real people (+0.06 to
+0.17). Twins show personality *more* clearly than people do. What they miss
is that real giving mostly depends on things the questionnaires do not
capture. The twins' trait effects line up only loosely with the people's
(profile correlation +0.33, CI −0.14 to +0.66).

<img src="docs/images/replay_fig3_traits.png" width="460" alt="Scatter plot of 23 traits: each trait's correlation with donation among real people on the x-axis and among their twins on the y-axis. Real-people values cluster near zero; twin values spread up to about 0.6. Universalism, agreeableness, benevolence and care sit far above the diagonal.">

**9. Too generous and too alike, again.** The median twin gave 50 cents;
the median person gave 4. 96% of twins gave something, against 52% of
people, so whether a twin gave anything at all agreed with its person in only
53% of chats, about a coin flip. Twin donations spread about half as much as
real ones (SD 30 against 55 cents). Without a persona the agents were even
more uniform: 77% of them gave exactly 50 cents. The weak match is not twin
noise: replaying the same chat ranks the twins the same way (ρ = 0.82).

<img src="docs/images/replay_fig2_distribution.png" alt="Histogram of donations in 10-cent bins. Real people pile up at zero (over half) with smaller peaks at 50 and 100 cents and a few full 200-cent gifts. Twins spread between 20 and 110 cents with almost no zeros. Persona-less agents sit mostly at 50 cents.">

| Pre-registered ([HYPOTHESES-replay.md](HYPOTHESES-replay.md)) | Result |
|---|---|
| R1. The persona adds individual information beyond the script | Held before correction (+0.12, p = 0.017); **not after** (Holm p = 0.07) |
| R2. Twins do not beat the survey regression | Held (0.09 against 0.19) |
| R3. Twins are too alike and too generous | Held (SD 30 vs 55 cents; median 50 vs 4) |
| R4. Trait effects: right direction, exaggerated | Exaggerated, held (agreeableness +0.58 vs +0.16, care +0.53 vs +0.17); same direction across traits **not shown** |
| R5. Twins are more consistent than people across chats | **Not shown** (0.72 vs 0.56, CI of the difference −0.04 to +0.35) |

Two departures from the plan, both conservative or neutral: the Holm family
has eight tests, not five (R3 and R4 have parts), and R5's reference value was
pre-registered as 0.66 from file order; the analysis compares both on the same
chats in the order they happened (0.56). Neither changes a conclusion.

**What this means for the redesign.** The twins already show personality
differences clearly; too clearly. The gap is matching *the person*, and the
ceiling check says where it comes from: questionnaires hold little of what
makes one person give more than another. The next designs should give twins
evidence of what their person actually did (choices, past behavior) rather
than more questionnaire scores, and should be judged against the survey
regression and against people's consistency with themselves, not against
zero.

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
- **The replay twin's persuader is a fixed script.** It cannot answer what
  the twin says, and early messages sometimes answer small talk the twin
  never made. Twin and control read the same scripts, so this affects both;
  39% of scripts end before the persuader asks for money.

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
  stopped. The main run made 77,031 API calls for $13.52; the replay test's
  full run made 8,914 calls for $1.03; all runs, including the dropped
  designs and pilots, cost about $20.

## How the design got here

This is the third design, and the record of why is part of the work.

1. **Poker (dropped).** Twins played Leduc Hold'em against each other and
   against a Nash-equilibrium bot computed with CFR+ (exploitability below
   0.0001 chips per hand, matching the game's published value). It was built,
   tested and audited, including a fix for an information leak in duplicate
   play, and then dropped on measured power: one hand swings about ±4 chips,
   while skill gaps between LLM players are 0.05–0.2 chips per hand, so
   ranking players needs 3,000 to 44,000 hands each. The plan had 120. The
   code is kept on the [`poker-archive`](https://github.com/fengxiao101/digital-twin-persuasion/tree/poker-archive) branch.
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

58 automated tests pass (2026-12-19). They show that:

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
- **The replay test cannot leak the answer.** A test re-derives the script
  cut independently for all 1,017 chats: no shown message follows anything
  the person said about money, giving or charity. Changing every recorded
  donation leaves every persona unchanged, and the donation never appears in
  any request.
- **The statistics find what is there, and only that.** On simulated
  matrices with known answers they recover persuader, listener and noise
  variance, detect a planted self-play effect, report near-zero reliability
  when there is no real persuader effect, and give an interval covering zero
  when listener and persuader effects are equal.

The run itself: all 6,400 pairs present exactly once, 633 replicated, every
chat with 8 messages, no message cut, 3 of 7,033 donations clamped. The
replay run: 2,794 records (982 twin chats, 982 control chats, 83 replicates,
747 no-chat baselines), none failed, none clamped, no reply cut.

Audits during the build found and fixed: persona-less agents merged into
one by the response cache, a column-name collision that put a 0–100 score
where a $0–5 amount belonged, messages cut mid-sentence in the first pilot,
and cache writes priced at the wrong rate. In the replay test: a twin
introducing itself by its player code (pilot; the prompt now says the code is
not a name), a no-chat record overwriting a chat's script details, and a
bootstrap that let a person drawn twice pair a chat with its own copy (its
interval excluded its own estimate). Each has a regression test.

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
| [`twins/p4g.py`](twins/p4g.py), [`twins/replay.py`](twins/replay.py) | The replay test: PersuasionForGood personas, leak-free scripts, the twin's turn loop |
| [`twins/replay_analysis.py`](twins/replay_analysis.py) | Every replay-test number and figure in this README |
| [`scripts/ceiling.py`](scripts/ceiling.py) | Free checks: survey predictability, people's own consistency, power |
| [`scripts/human_benchmark.py`](scripts/human_benchmark.py) | What predicts persuasion among real people |
| [`runs/persuasion/main/`](runs/persuasion/main/) | The full run: every conversation, survey and baseline, plus the analysis |
| [`runs/replay/main/`](runs/replay/main/) | The replay test: every record, plus the analysis |
| [`DESIGN.md`](DESIGN.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`HYPOTHESES-replay.md`](HYPOTHESES-replay.md) | The design, its logic checks, and what was predicted before the data |

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from twins.data import download; download()"      # both datasets, ~35 MB
.venv/bin/python -m pytest -q                                            # all tests
.venv/bin/python scripts/human_benchmark.py                              # the human benchmark
.venv/bin/python scripts/run_persuasion.py --fake --n-twins 8            # offline dry run, no key
echo "ANTHROPIC_API_KEY=..." > .env                                      # git-ignored
.venv/bin/python scripts/run_persuasion.py --run main --n-twins 72 --n-controls 8
.venv/bin/python scripts/analyze_persuasion.py runs/persuasion/main
.venv/bin/python scripts/ceiling.py                                      # free, no key
.venv/bin/python scripts/run_replay.py --fake --n-chats 40               # offline dry run
.venv/bin/python scripts/run_replay.py --run main && .venv/bin/python scripts/analyze_replay.py runs/replay/main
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
