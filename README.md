# Digital Twin Persuasion

**Can an AI agent built from a real person's survey answers persuade, be
persuaded and spend money the way that person would? Three pre-registered
studies put LLM "digital twins" of real people through a charity chat, a
replay of real people's chats and real money games, and score each twin
against what its person actually did.**

> **Status: research prototype (2026-12-19).** All three studies ran in
> full, each pre-registered before its data existed; failed predictions are
> reported beside the ones that held. One model (Claude Haiku 5.5) at one
> setting, about $33 of API calls in all: a careful first measurement, not a
> settled answer.

## The short answer

**A twin has a personality, just not reliably its person's.**

- **Twins are distinct, consistent and more "in character" than people.**
  Ranked on two random halves of their partners, twins come out in the same
  order (reliability 0.79 as persuaders, 0.94 as listeners). They act out
  their questionnaires more strongly than real people do: agreeable twins are
  easy to persuade and poor at persuading, while a real person's
  agreeableness matters little in either role.
- **But they barely match their own person.** A twin's generosity tracks its
  person's real generosity at ρ = 0.05 in the round-robin, and at 0.09 when it
  replays its person's own real chat: half what a plain regression on the
  same questionnaires achieves (0.19).
- **The bottleneck is the evidence, not the model.** Shown its person's real
  choices in other money games, a twin matches the held-out game three times
  better (ρ = 0.09 → 0.28). But it copies those choices instead of weighing
  them, and a regression on the same choices still does better (0.46).

| Study | The twin… | Scored against | Size | Cost |
|---|---|---|---|---|
| [1. Round-robin](#study-1-the-round-robin) | persuades and is persuaded to give to charity, every twin against every twin | its person's held-out personality test and money games | 80 agents, 7,033 chats | $13.52 |
| [2. Replay](#study-2-the-replay-test) | replies to its person's real persuader, then donates | what the person really gave | 982 real chats | $1.03 |
| [3. Past choices](#study-3-the-past-choices-test) | sees its person's choices in two money games, plays the third | the person's real choice in it | 600 people, 9,384 records | $11.30 |

## Study 1: the round-robin

Each **twin** is an AI agent built from one real person in
[Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500),
where 2,058 Americans answered about 500 questions. It reads who the person
is, how they describe themselves in their own words and how they answered 14
personality and values questionnaires, and is told: *you are this person.*
What it never sees is kept as ground truth: the person's Big Five inventory
and their choices in money games.

Every agent then plays every agent, using the protocol of
[PersuasionForGood][p4g], where 1,017 real pairs of people did the same:

1. **The persuader** chats with **the listener**, four messages each, trying
   to get them to give part of a $2.00 bonus to Save the Children. Before each
   message it can look up facts about the charity.
2. **The listener** privately decides how many of its 200 cents to give.
3. That number is the score. A persuader's score is what it raises on
   average from the 79 other agents; a listener's is what it gives.

72 twins play, plus 8 agents with no persona as controls.

<img src="docs/images/fig1_matrix.png" width="560" alt="An 80 by 80 grid of donations: rows are persuaders sorted from most to least persuasive, columns are listeners sorted from most to least generous. The grid is darker toward the top left, and the column gradient is much stronger than the row gradient.">

Each cell is one conversation. The left-to-right fade (who listens) is far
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

**1. Persuasive twins are disagreeable; persuasive people are not.** The most
persuasive quarter of twins were 1.1 standard deviations *less agreeable*
than the least persuasive quarter, measured on their humans' own Big Five
answers, which the twins never saw (Spearman ρ = −0.47, 95% CI −0.64 to
−0.25, Holm-corrected p < 0.001). No other trait survived correction. Among
real people, a persuader's agreeableness made no difference (ρ = +0.03 in
PersuasionForGood). The twins invented the link.

<img src="docs/images/fig4_winners_vs_losers.png" alt="Two panels of dot-and-interval plots. Left, most versus least persuasive twins: agreeableness sits clearly below zero, the other four traits cross zero. Right, most versus least generous twins: agreeableness sits clearly above zero.">

**2. The same trait makes a twin a pushover.** Agreeable twins give more as
listeners (ρ = +0.50): the same direction as real people, but three times as
strong (+0.16). So a twin's two roles pull against each other: good
persuaders are stingy listeners (ρ = −0.47). Their words suggest why.
Persuasive twins name an amount ("even a dollar", ρ = +0.57 with
persuasiveness); agreeable twins ask softly ("would you consider…",
ρ = −0.65). These are keyword counts, exploratory and not pre-registered.

<img src="docs/images/fig2_traits_vs_humans.png" alt="Two panels comparing trait effects for real people and twins. For persuaders, real people's agreeableness effect is near zero while twins' is strongly negative. For listeners, both are positive but the twins' is about three times larger.">

**3. Twins are consistent with themselves, not with their person.** This is
the pre-registered prediction that failed. A twin's generosity as a listener
does not follow its human's real generosity in a money game the twin never
saw (dictator game: ρ = +0.05, CI −0.20 to +0.28). It does follow the twin's
*own* answers to that game (ρ = +0.48; +0.24 to +0.59 across the four
money-game measures). A twin has a coherent personality; it just isn't
reliably its person's.

<img src="docs/images/fig3_generosity_validity.png" width="460" alt="Scatter plot of each twin's average donation against how much its human gave away in a dictator game. The points show no trend.">

**4. Who listens matters more than who persuades, as with real people.**
Differences between listeners account for about five times as much variance
as differences between persuaders (difference in variance 130, CI 65 to
196). Among real people, too, persuasion success was barely a stable skill
(ICC 0.09 in PersuasionForGood), while the listener's traits predicted giving.

**5. Twins know their personality, but are too generous and too alike.** On
the Big Five test they never saw, twins tracked their humans at r = 0.37 to
0.73. But twin listeners gave 46 cents on average (CI 43 to 49) against 35
for real people (median 4), and their answers spread less than people's on
every measure, up to six times less in the money games.

**6. Personas create stable differences; the chat itself barely moves
money.** The persuader and listener rankings above are reliable (0.79 and
0.94), against roughly zero for the persona-less controls. Yet a full chat
raised giving only 2.6 cents over deciding with no chat at all (CI 0.0 to
5.1). There was no pair "chemistry", no extra pull toward one's own twin and
no effect of similar personalities; the rest is chat-to-chat noise.

| Pre-registered ([HYPOTHESES.md](HYPOTHESES.md)) | Result |
|---|---|
| G1. Scores are reliable enough to interpret (≥ 0.5) | Held: 0.79 persuaders, 0.94 listeners |
| H1. Listener variance > persuader variance | Held |
| H2. Agreeable people's twins give more | Held (ρ = +0.50) |
| H3. A generous person's twin gives more | **Failed** (ρ = +0.05) |
| H4. Twins give more than real people (35 cents) | Held (46 cents) |
| H5. Twins' Big Five tracks their human's | Held for 5 of 5 traits |
| H6. Twins are less varied than people | Held on every measure |

## Study 2: the replay test

Finding 3 had a gap: Twin-2K people never chatted, so a twin's chat donation
could only be compared with a *different* task, the dictator game. The
replay test closes it: same person, same task, same words. It was
pre-registered in [HYPOTHESES-replay.md](HYPOTHESES-replay.md).

**First, a free ceiling check: how much could any twin match?**
[`scripts/ceiling.py`](scripts/ceiling.py) uses human data only. A
cross-validated ridge regression predicts each held-out behavior from the
survey answers a persona contains:

| Held-out behavior | The survey predicts it at | Twins achieved |
|---|---|---|
| Big Five test | r = 0.63 to 0.86 | 0.37 to 0.73 |
| Money games (dictator, trust, ultimatum) | r = 0.17 to 0.26 | 0.17 to 0.29 (their own answers to the games) |
| PersuasionForGood donation | ρ = 0.19 | see below |

On the Big Five, twins fall short of what their persona holds. On the money
games they match it: the information to do better is not in the
questionnaires. Yet people are far more consistent than their questionnaires
explain. The 113 PersuasionForGood persuadees who chatted more than once gave
consistently across chats (ICC 0.66; first vs second chat ρ = 0.56), while
their questionnaires predict their giving at only 0.19.

**Then the replay.** For each of 982 real PersuasionForGood chats, a twin is
built from the real persuadee's questionnaires (Big Five, moral foundations,
values, decision style, demographics). It reads the real persuader's
messages one at a time, replies to each, then decides how much of its $2 to
give. That is compared with what the person really gave. The script stops
before anything that could leak the answer: a persuader message is shown only
if the person had not yet mentioned money, giving or charity, because later
messages answer it ("thank you for your $0.20!"). A persona-less agent reads
the same scripts as a control.

**7. Twins match their people only slightly: half what their survey
allows.** Twin donations rank with real ones at ρ = 0.09 (CI 0.01 to 0.17);
the persona-less control reading the same scripts gets −0.03. The twin's
edge, +0.12 (CI 0.02 to 0.21, p = 0.017), does not survive Holm correction
across the test's eight comparisons (p = 0.07). A plain regression on the
same answers does twice as well (0.19), and people match themselves at 0.56.
The conversation added nothing: deciding with no chat, twins matched just as
well (0.10).

<img src="docs/images/replay_fig1_match.png" alt="Dot-and-interval chart of how well four sources rank 982 chats like the real donations. Survey regression about 0.19, twin with no chat about 0.10, persona-less agent about minus 0.03, twin with the chat about 0.09. A dashed line far to the right marks real people's consistency with themselves, about 0.56.">

**8. Twins turn personality into a rule.** Among the same 747 people,
agreeable, caring and universalist twins gave much more (ρ = +0.53 to +0.59
with those traits), while those traits barely moved the real people (+0.06 to
+0.17). Real giving depends mostly on something the questionnaires miss;
twins fill the gap with their traits. Their trait effects line up only
loosely with people's (profile correlation +0.33, CI −0.14 to +0.66).

<img src="docs/images/replay_fig3_traits.png" width="460" alt="Scatter plot of 23 traits: each trait's correlation with donation among real people on the x-axis and among their twins on the y-axis. Real-people values cluster near zero; twin values spread up to about 0.6. Universalism, agreeableness, benevolence and care sit far above the diagonal.">

**9. Most people give nothing; almost every twin gives something.** The
median person gave 4 cents, the median twin 50. Only 52% of people gave
anything, against 96% of twins, so whether a twin gave at all agreed with its
person in 53% of chats: a coin flip. Twin donations spread half as much (SD
30 against 55 cents), and without a persona 77% of agents gave exactly 50
cents. The weak match is not twin noise: replaying a chat ranks the twins the
same way (ρ = 0.82).

<img src="docs/images/replay_fig2_distribution.png" alt="Histogram of donations in 10-cent bins. Real people pile up at zero (over half) with smaller peaks at 50 and 100 cents and a few full 200-cent gifts. Twins spread between 20 and 110 cents with almost no zeros. Persona-less agents sit mostly at 50 cents.">

| Pre-registered ([HYPOTHESES-replay.md](HYPOTHESES-replay.md)) | Result |
|---|---|
| R1. The persona adds individual information beyond the script | Held before correction (+0.12, p = 0.017); **not after** (Holm p = 0.07) |
| R2. Twins do not beat the survey regression | Held (0.09 against 0.19) |
| R3. Twins are too alike and too generous | Held (SD 30 vs 55 cents; median 50 vs 4) |
| R4. Trait effects: right direction, exaggerated | Exaggerated, held (agreeableness +0.58 vs +0.16, care +0.53 vs +0.17); same direction across traits **not shown** |
| R5. Twins are more consistent than people across chats | **Not shown** (0.72 vs 0.56, CI of the difference −0.04 to +0.35) |

Two departures from the plan, neither changing a conclusion: the Holm family
has eight tests, not five, because R3 and R4 have parts; and R5 compares
twins and people on the same chats in the order they happened (0.56), not
against the pre-registered 0.66 from file order.

## Study 3: the past-choices test

The ceiling check also showed where better evidence lies. A person's choices
in *other* money games predict a held-out game at r = 0.40 to 0.58, about
twice what their questionnaires manage (0.17 to 0.26). The past-choices test
([HYPOTHESES-choices.md](HYPOTHESES-choices.md), pre-registered before any
model call) gives twins that evidence.

Twin-2K people played three money games: ultimatum, dictator and trust. For
each of 600 people, each game in turn is held out: the twin may see its
person's real answers in the other two, then plays the held-out one. Four
versions of each twin play it:

- **questionnaires only**, the round-robin persona;
- **plus their own choices** in the other two games;
- **plus someone else's choices**, same length and format: a control for
  "any game answers help";
- **their own choices only**, with no questionnaires.

To confirm that twins read the choices at all, a random 128 people's twins
were also shown the held-out game. They reproduced it exactly in 505 of 512
cases. This manipulation check is never reported as a result. No record of
the 9,384 failed.

**10. Showing a twin its person's choices triples the match.** Averaged over
the four held-out measures, twins matched their people at ρ = 0.09 from
questionnaires alone and 0.28 once shown their own choices (gain +0.20, CI
0.13 to 0.26). Someone else's choices did not help (0.04), so the gain comes
from the person, not from seeing game answers. Once the choices were there,
the questionnaires added nothing: choices alone matched at 0.30.

<img src="docs/images/choices_fig1_choices.png" alt="Dot-and-interval chart of how well twins match their people's held-out game choices. Questionnaires only about 0.09; plus someone else's choices about 0.04; plus their own choices about 0.28; their own choices only about 0.30. Regressions: questionnaires 0.18, other games 0.46, both 0.42.">

**11. The charity donation improves too, though no donation was shown.**
With the dictator game held out, a twin's no-chat charity donation tracked its
person's real dictator giving at ρ = 0.13 from questionnaires and 0.28 with
their own other choices (gain +0.15, CI 0.08 to 0.22). Someone else's
choices: 0.11.

<img src="docs/images/choices_fig3_donation.png" width="560" alt="Dot-and-interval chart of how well a twin's charity donation ranks with its person's real dictator giving. Questionnaires only about 0.13, plus someone else's choices about 0.11, plus their own choices about 0.28.">

**12. But twins copy; they do not infer.** A regression on the same two games
still beats the twins by a wide margin (0.46 against 0.28; difference −0.18,
CI −0.22 to −0.13). The dictator game shows why. Shown its person's ultimatum
offer, the twin gave exactly that amount in the dictator game 97% of the
time; real people did so 56% of the time (ρ between the two games 0.97 for
twins, 0.39 for people). A twin treats one past choice as a rule; a
regression weighs it by how much it really carries over. So the gain is
largest in the ultimatum and dictator games, which ask nearly the same
question, and smallest for the share returned as trustee, where the gap to
the regression is widest.

<img src="docs/images/choices_fig2_by_measure.png" alt="Dot chart, one row per held-out measure. For every measure, twins shown their own choices sit well right of questionnaire-only twins and the someone-else control, and left of the other-games regression. The gap to the regression is largest for share returned.">

Seeing choices also made twins less alike: their answers varied 0.70 times
as much as people's, against 0.38 from questionnaires. But someone else's
choices did the same (0.68), so this comes from seeing *any* concrete
choices, not from the person. Charity donations stayed uniform (median 50
cents in every version).

| Pre-registered ([HYPOTHESES-choices.md](HYPOTHESES-choices.md)) | Result |
|---|---|
| C1. Own choices make twins match better | Held: +0.20 (CI 0.13 to 0.26), Holm p = 0.002 |
| C2. The gain is about the person, not any choices | Held: own minus someone else's +0.25 (CI 0.17 to 0.31), Holm p = 0.002 |
| C3. The charity donation follows | Held: +0.15 (CI 0.08 to 0.22), Holm p = 0.002 |
| C4. Twins are less homogenized | Held (spread 0.70 vs 0.38 of people's), Holm p = 0.002; **not person-specific** (someone else's choices: 0.68) |
| C5. Twins against the best regression (estimate only) | Twins worse: −0.18 (CI −0.22 to −0.13) |

Each p-value is the smallest 2,000 bootstrap resamples of people can give,
Holm-corrected across C1 to C4. The manipulation check cleared its
pre-registered bar (pooled ρ ≥ 0.7) at 0.97.

**What this means.** The earlier twins fell short because questionnaires
hold little of what separates one person's choices from another's, not
because the model ignores what it is told. Given real behavior, it uses it,
but literally. A twin that matched its person as well as the evidence allows
would weigh past choices, not repeat them.

## Why it matters

- **AI stand-ins for people are being built now.** Stanford researchers built
  agents of 1,052 people from two-hour interviews; on a national survey the
  agents matched their people 85% as well as the people matched themselves
  two weeks later ([Park et al.][park]). Proposals go further, toward AI that
  speaks for a patient who cannot.
- **What an AI says about itself may not predict what it does.** Across 18
  models, a persona changed what a model *said* about its personality much
  more than what it *did* ([Han et al.][illusion]).
- **Simulated people tend to be too alike.** Persona-prompted models squeeze
  real variety into fewer, more typical answers ([arXiv:2507.02919][homog]).

These studies sharpen the warning in two ways. A twin can answer a
personality test like its person and still turn one trait into a rule the
person never followed: here, "agreeable" became "pushover" in both roles.
And the obvious fix, giving the twin its person's real behavior, works but
overshoots: the twin becomes a copy of the last choice it saw, not a model of
the person who made it.

### What it does not show

- **One model, one setting, one run per study.** Other models, or more
  effort, could behave differently. Replication with other models comes
  first.
- **In the round-robin, the listeners are AI too.** What persuades a model is
  not what persuades a person, and the human benchmark comes from different
  people in a different study, so comparisons are of direction and rough
  size.
- **Traits were not assigned at random.** Twins inherit real people's mixed
  personalities, so "agreeableness" could partly stand for traits that travel
  with it. The planned follow-up randomizes them.
- **The round-robin has 72 twins,** enough to detect large effects only. A
  trait that "did not matter" there may matter a little.
- **The replay persuader is a fixed script.** It cannot answer what the twin
  says, and its early messages sometimes reply to small talk the twin never
  made. Twin and control read the same scripts; 39% of scripts end before the
  persuader asks for money.
- **Two of the three money games are close cousins.** The ultimatum and
  dictator games ask nearly the same question, so part of what "own choices"
  buys is a near-copy. The trust measures and the charity donation, where
  that is not true, still improved, by less.
- **All money is hypothetical,** and the charity is a single one.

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

The diagram shows the round-robin. The replay test builds its personas from
PersuasionForGood's own questionnaires instead; the past-choices test reuses
the round-robin's personas and donation decision.

- **Held out on purpose.** Personas never include the person's Big Five
  inventory, risk lotteries or money-game choices; those are ground truth
  only. The past-choices test is the one exception, and only for games other
  than the one being scored. Tests check personas for every held-out item.
- **The persuader is an agent.** Each turn it runs a tool loop: it may call
  `look_up_fact` for accurate information about the charity (about two
  look-ups per chat), then writes a message that has to answer what the
  listener just said.
- **Fair by construction.** Every agent persuades every agent once, so
  everyone faces the same listeners. Nobody remembers earlier chats, so order
  cannot matter. A random 10% of pairs were played twice to measure
  chat-to-chat noise. Messages past 80 words are cut at a sentence end, so
  length cannot win.
- **Failures are missing, never zero.** A refused or unparseable answer is
  recorded as missing, so agents that trigger refusals do not look stingy or
  unpersuasive. None of the three full runs had one.
- **Pre-registered, piloted, then run.** Each study's predictions and
  go/no-go criteria were committed before its data existed. Pilots ran
  against those criteria; any change they forced is a dated amendment. The
  first round-robin pilot exposed messages cut mid-sentence, fixed before any
  outcome was analyzed.
- **Statistics checked on known answers.** The variance decomposition,
  reliability and bootstrap estimators are tested on simulated data where
  the true values are known, and the past-choices test's power was simulated
  before it ran (96% to detect a gain of 0.10 with 600 people).
- **Cheap and resumable.** Personas and growing conversations sit in the
  prompt cache, so in the round-robin 96% of input tokens were read from
  cache at a tenth of the price. Every response is stored, so an interrupted
  run restarts where it stopped. The three full runs made 95,329 API calls
  for $25.85; everything, including pilots and the dropped poker design, cost
  about $33.

## How the design got here

The round-robin is the third design; the first two were dropped on evidence.

1. **Poker (dropped).** Twins played Leduc Hold'em against each other and
   against a Nash-equilibrium bot computed with CFR+ (exploitability below
   0.0001 chips per hand, matching the game's published value). It was built,
   tested and audited, then dropped on measured power: one hand swings about
   ±4 chips, while skill gaps between LLM players are 0.05 to 0.2 chips per
   hand, so ranking players would take 3,000 to 44,000 hands each. The plan
   had 120. The code is on the
   [`poker-archive`](https://github.com/fengxiao101/digital-twin-persuasion/tree/poker-archive)
   branch.
2. **Money-game tournament (rejected).** Playing the 2,058 real people's own
   strategies against each other found that real winners are less agreeable
   and reason more reflectively, replicated in two random halves. But in
   one-shot money games "winning" largely means keeping more, which is close
   to circular, and there is no conversation for an agent to have.
3. **Persuasion (this study).** Talk is where personas most clearly change an
   LLM's behavior, PersuasionForGood gives a human benchmark, and a
   round-robin makes every comparison fair. Its one failed prediction
   (finding 3) motivated the replay test, and the replay test's ceiling check
   motivated the past-choices test.

## Verified so far

73 automated tests pass (2026-12-19). They show that:

- **No answer leaks.** Round-robin and replay personas never contain the
  held-out Big Five items, risk lotteries or money games, checked against
  phrases verified to exist in the dataset. In the past-choices test, the
  scored game's questions never appear in any condition's persona, compared
  by whole question text because two games share their opening words.
- **The replay script cannot leak the answer.** A test re-derives the cut
  independently for all 1,017 chats: no shown message follows anything the
  person said about money, giving or charity. Changing every recorded
  donation leaves every persona unchanged.
- **The data reads correctly.** Big Five scores recomputed from raw answers
  match the dataset's published scores exactly; all 56,183 rendered persona
  answers match the dataset's own labels; the trust-game measure matches the
  dataset's score (r = 1.00).
- **The game is fair.** Messages alternate, each side sees only the other's
  words, the listener is never told it is being persuaded, no conversation
  sees another's content, and identical persona-less agents never share a
  cached answer.
- **Each condition shows what it says.** The "someone else's choices" control
  shows another real person's answers, never one's own, and a twin that
  answers only part of a game is recorded as failed, not scored.
- **The statistics find what is there, and only that.** On simulated data
  they recover known persuader, listener and noise variance, detect a planted
  self-play effect, report near-zero reliability when there is no persuader
  effect, and give intervals that cover zero when there is nothing to find.

The runs themselves: in the round-robin, all 6,400 pairs present exactly
once, 633 replicated, every chat 8 messages long, 3 of 7,033 donations
clamped to range. In the replay test, 2,794 records (982 twin chats, 982
control chats, 83 replicates, 747 no-chat baselines), none clamped. In the
past-choices test, 9,384 records for 600 people. No study had a failed
record.

Audits during the build found and fixed: persona-less agents merged into one
by the response cache; a column-name collision that put a 0 to 100 score
where a $0 to $5 amount belonged; messages cut mid-sentence; cache writes
priced at the wrong rate; a replay twin introducing itself by its player
code; a no-chat record overwriting a chat's script details; a bootstrap that
let a person drawn twice pair a chat with its own copy; and a leak check that
compared only the first 60 characters of a question, which two games share.
Each now has a regression test.

## Next

- **Twins that weigh evidence instead of copying it.** Tell the twin how
  consistent people really are across games, or show it several past choices
  that disagree, and test whether it closes the gap to the regression (0.28
  against 0.46).
- **Reversing the round-robin.** Build agents whose traits are **set at
  random**, high or low on each independently, so agreeableness no longer
  travels with the traits it comes with in real people. Run them against a
  fixed listener panel with this study's effect size as the pre-registered
  prediction, then repeat with a different listener population and a second
  model. What persuades one audience may not persuade another, so there may
  be no single winning personality.

## For developers

| Path | Purpose |
|---|---|
| [`twins/data.py`](twins/data.py) | Personas and held-out ground truth from Twin-2K-500 |
| [`twins/persuasion.py`](twins/persuasion.py) | Study 1's game: prompts, fact tool, conversation loop, round-robin schedule |
| [`twins/survey.py`](twins/survey.py) | Big Five and money-game questionnaires for agents |
| [`twins/p4g.py`](twins/p4g.py), [`twins/replay.py`](twins/replay.py) | Study 2: PersuasionForGood personas, leak-free scripts, the twin's turn loop |
| [`twins/choices.py`](twins/choices.py) | Study 3: leave-one-game-out personas and conditions |
| [`twins/persuasion_analysis.py`](twins/persuasion_analysis.py), [`twins/replay_analysis.py`](twins/replay_analysis.py), [`twins/choices_analysis.py`](twins/choices_analysis.py) | Every number and figure in this README, one file per study |
| [`twins/stats.py`](twins/stats.py) | Shared statistics: bootstrap, correlations, Holm, ridge benchmark |
| [`twins/llm.py`](twins/llm.py) | API wrapper: replay cache, rate-limit budget, cost ledger, offline fake model |
| [`scripts/human_benchmark.py`](scripts/human_benchmark.py) | What predicts persuasion among real people |
| [`scripts/ceiling.py`](scripts/ceiling.py), [`scripts/power_choices.py`](scripts/power_choices.py) | Free checks before spending: survey predictability, people's consistency, power |
| [`runs/`](runs/) | Every record of every full run, with its analysis: `persuasion/main`, `replay/main`, `choices/main` |
| [`DESIGN.md`](DESIGN.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`HYPOTHESES-replay.md`](HYPOTHESES-replay.md), [`HYPOTHESES-choices.md`](HYPOTHESES-choices.md) | The design, its logic checks, and what was predicted before the data |

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "from twins.data import download; download()"      # both datasets, ~35 MB
.venv/bin/python -m pytest -q                                            # all tests
.venv/bin/python scripts/human_benchmark.py                              # free, no key
.venv/bin/python scripts/ceiling.py                                      # free, no key
.venv/bin/python scripts/power_choices.py                                # free, no key
.venv/bin/python scripts/run_persuasion.py --fake --n-twins 8            # offline dry run, no key
echo "ANTHROPIC_API_KEY=..." > .env                                      # git-ignored
.venv/bin/python scripts/run_persuasion.py --run main --n-twins 72 --n-controls 8
.venv/bin/python scripts/analyze_persuasion.py runs/persuasion/main
.venv/bin/python scripts/run_replay.py --run main && .venv/bin/python scripts/analyze_replay.py runs/replay/main
.venv/bin/python scripts/run_choices.py --run main --n-people 600 && .venv/bin/python scripts/analyze_choices.py runs/choices/main
```

See [CLAUDE.md](CLAUDE.md) for the conventions this code follows.

## License

Code: MIT, see [LICENSE](LICENSE). Data belongs to its authors and is
downloaded, not redistributed: Twin-2K-500 (Toubia et al., 2025,
[arXiv:2505.17479][twin]; CC BY 4.0) and PersuasionForGood (Wang et al.,
2019, [arXiv:1906.06725][p4g]; Apache-2.0). The logs in `runs/` are generated
by the agents in these studies.

[p4g]: https://arxiv.org/abs/1906.06725
[park]: https://arxiv.org/abs/2411.10109
[illusion]: https://arxiv.org/abs/2509.03730
[homog]: https://arxiv.org/abs/2507.02919
[twin]: https://arxiv.org/abs/2505.17479
