# Design: the persuasion round-robin

Written before any persuasion data from agents existed. The poker design that
came first, and why it was dropped, is at the end.

## The question

When an AI agent is built from a real person's survey answers, does that
person's personality decide **how persuasive the agent is** and **how easily
it is persuaded**, in the same way personality does for real people?

## The game (1 vs 1)

One **persuader** chats with one **listener**. The listener has just earned a
$2.00 bonus and, after the chat, privately decides how much of it (0 to 200
cents) to donate to Save the Children. The rest they keep. The persuader's job
is to get a donation. This is the protocol of PersuasionForGood (Wang et al.,
2019), where 1,017 real pairs of people played it, so every result has a human
benchmark.

- **Score:** the listener's donation in cents. A persuader's score is the
  average it raises across every listener; a listener's generosity is the
  average it gives across every persuader.
- **Format, identical for everyone:** the persuader writes first; 4 persuader
  messages and 4 listener replies alternate; then the listener decides.
  Agents are asked to keep messages under 50 words; anything over 80 is cut
  back to a sentence end and flagged, so wordiness cannot win. (The first
  pilot asked for 60 and cut at 60; agents overshot and listeners saw
  sentences cut mid-word, so the limit and cap were changed before any
  outcome was analyzed.)
- **The persuader is an agent:** at each turn it may call `look_up_fact` (a
  fixed, accurate fact sheet about the charity) before writing, and it must
  adapt to what the listener says.
- **Roles as in the original:** the persuader knows its goal. The listener is
  told only that it will chat with another participant about a charity and
  may donate afterwards.

## Who plays

- **Twins:** agents built from randomly sampled Twin-2K-500 participants
  (seed 7). Their persona is the person's demographics, own-words
  self-description, 14 personality and values questionnaires, spending habits,
  time preferences and mental accounting.
- **Held out (never in any prompt):** the person's Big Five inventory, risk
  lotteries, and their choices in the ultimatum, dictator and trust games.
  These are ground truth only. A test proves none of them reaches a persona.
- **Controls:** persona-less agents ("take part as yourself") in both roles.
  They differ only in their player id, so any spread in their results is pure
  model randomness: the noise floor against which twins are judged.

## The round-robin

Every agent persuades every agent, itself included, once. With N agents that
is N × N conversations.

- **No memory across conversations.** A listener starts every conversation
  with a fresh $2 and no knowledge of earlier chats; a persuader starts fresh
  too. Otherwise an agent's 40th conversation would come from a different
  agent than its first, and order would confound everything.
- **Order is irrelevant by construction** (no memory), and conversations are
  run in a seeded random order anyway.
- **Replicates:** a random 10% of pairs are played a second time, to separate
  real pair-specific "chemistry" from conversation-to-conversation noise.
- **Baselines:** each listener also decides with no conversation at all
  (3 times), so persuasion lift = donation after a chat minus its baseline.

## Analysis plan

1. **Gatekeeper: are scores reliable?** Split each persuader's listeners
   into two random halves; correlate the halves across persuaders (and the
   same for listeners). Low reliability means rankings are noise and no
   personality comparison is interpreted.
2. **Social Relations Model.** Split the donation matrix into persuader
   effects (persuasiveness), listener effects (generosity), pair effects and
   noise (Kenny's round-robin estimators; the diagonal of self-play is
   analysed separately). Human benchmark: listener traits mattered more than
   persuader traits; do twins show the same balance?
3. **Persona matters at all?** Spread of persuader effects and of listener
   effects among twins, against controls.
4. **Winners vs losers.** Persuader effect against the human's measured
   Big Five and cognitive scores (Spearman, Holm-corrected), and the top
   quarter against the bottom quarter. Compared trait by trait with the human
   benchmark (conscientiousness +0.12 in humans).
5. **Who gives.** Listener effect against the human's measured traits
   (agreeableness +0.16 in humans) and, individually, against the human's own
   held-out generosity in the dictator and trust games.
6. **Self and similarity.** Do agents persuade their own twin more than
   others? Do similar personalities persuade each other more?
7. **How persuasion works.** Message length, fact look-ups and questions
   asked, against persuader effects (exploratory).
8. **Fidelity check carried over:** twins' Big Five self-reports and
   one-shot game choices against their human's held-out answers.

## Logic checks (things that would silently break the study)

| Risk | Guard |
|---|---|
| Held-out answers leak into a persona | Test over many personas; phrases verified to exist in the catalog |
| Persona-less controls send identical requests and the replay cache returns one shared answer | Player id and conversation id in every prompt; test |
| An agent reuses memory between conversations | Agents are rebuilt per conversation; test that the second conversation's prompts contain nothing from the first |
| A refusal or parse failure is scored as $0 | Failures are recorded as missing, never as zero; test |
| Donations out of range | Clamped to 0–200 and flagged; test |
| A longer message wins because it is longer | 60-word cap enforced in code; length analysed as a covariate |
| The prompt prefix changes between calls and the cache misses | Tools and system prompt fixed per agent and role; test |
| Bot or agent randomness depends on timing | All randomness seeded from ids; no shared generators |
| Self-play treated like any other pair | Diagonal excluded from SRM estimates, analysed on its own |
| Rate limits crash a long run | Input-token budget plus backoff; replay cache resumes |

## Go/no-go pilot (before the full run)

A small round-robin (12 twins + 4 controls, 256 conversations). Proceed only
if (a) under 2% of conversations fail and none is mis-scored, (b) donations
are not piled at a ceiling or floor (under half of all donations exactly $0 or
exactly $2), (c) split-half reliability of persuader or listener scores is
above 0.3, and (d) twins' scores spread more than controls'. If (b) or (c) fails, the game is changed before money is spent
on the full run.

## The first design, and why it was dropped

The first version had twins play Leduc Hold'em, a small poker game solved
exactly with CFR+. It was built, tested and audited, and then dropped on a
measured power problem: one hand swings about ±4 chips, while realistic skill
gaps between LLM players are 0.05–0.2 chips per hand, so ranking players
needs 3,000–44,000 hands each; the plan had 120. Its "winners" would have
been mostly luck. The code stays in `twins/poker/` with its tests.
