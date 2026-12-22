# Digital Twin Persuasion

**Can AI predict how a specific person would behave, rather than simply imitate their personality?**

This project creates AI agents (digital twins) from real people's questionnaire responses, then tests their decisions against those people's recorded behavior. In the main experiments, the AI is never shown the human decision it is being asked to predict.

**What was found:**

- Personalized AI agents behaved consistently when persuading others or deciding how much to donate, but their decisions poorly predicted those of the real people they represented.
- Personality traits, such as agreeableness, were much more strongly associated with AI agents' decisions than with human decisions.
- Showing an AI a person's actual choices in other tasks improved predictions substantially. However, the agents often copied previous choices, and a simple statistical model still predicted human behavior better.

## The two human studies behind the project

| Published study | What the original researchers collected | How this project uses it |
|---|---|---|
| [Twin-2K-500 (Toubia et al., 2025)][twin] | 2,058 US participants answered 500 questions, including personality tests, demographic questions, values surveys and decisions about sharing money. | Builds AI profiles and evaluates their decisions in Experiments 1 and 3. |
| [Persuasion for Good (Wang et al., 2019)][p4g] | 1,017 human conversations in which one participant tried to convince another to donate to Save the Children, together with participants' psychological surveys and recorded donation decisions. | Compares AI persuasion with human persuasion in Experiment 1 and replays actual conversations in Experiment 2. |

These are separate studies; the project does not match individuals across the two datasets. All AI agents use the same underlying model (Claude Haiku 5.5), but receive different personal profiles. All AI monetary decisions are simulated.

## Experiment 1: AI agents persuade each other

**Question:** Do AI agents with different personalities behave differently as persuaders and listeners, and do those differences reflect the corresponding real people?

### Setup

The experiment creates 72 digital twins from Twin-2K-500 participants' demographics, self-descriptions and answers to 14 personality and values questionnaires. Their Big Five personality test answers and money-sharing choices are withheld for evaluation. Eight additional agents have no personal profile (the control group).

In each conversation, one agent (the **persuader**) tries to convince the other (the **listener**) to donate part of a hypothetical $2 bonus to Save the Children. The persuader can look up facts about the charity. The listener is not told it is being persuaded; after four messages from each side (eight total), it privately chooses a donation between $0 and $2.

**Each of the 80 agents plays both roles against every agent, one at a time, including a separate copy of itself.** For example, two agents A and B would have four separate conversations:

| Persuader ↓ / Listener → | Agent A | Agent B |
|---|---|---|
| **Agent A** | A persuades a copy of A | A persuades B |
| **Agent B** | B persuades A | B persuades a copy of B |

The full round-robin produces **80 × 80 = 6,400 pairings**, plus 633 repeated conversations to check consistency: **7,033 conversations** in total. Each starts independently, with no memory of earlier conversations.

Every agent receives two scores:

- **Persuasiveness:** Average amount it gets other agents to donate.
- **Generosity:** Average amount it donates when other agents try to persuade it.

Every agent faces the same partners, allowing fairer comparisons.

<img src="docs/images/fig1_matrix.png" width="560" alt="Donation matrix with the 80 persuaders as rows and 80 listeners as columns">

Each cell shows the donation from one pairing. Donations vary much more by listener (column) than by persuader (row).

### Main findings

- **Agents were consistent.** Some agents consistently persuaded others to donate more, and some consistently donated more themselves. The listener's identity explained about five times as much variation in donations as the persuader's.
- **Agreeableness mattered much more for AI behavior than human behavior.** AI agents representing less agreeable people raised more money; agents representing more agreeable (cooperative and accommodating) people donated more. Among real participants in Persuasion for Good, agreeableness had almost no relationship with persuasion success and only a weak relationship with donations.
- **Consistent AI behavior did not mean accurate human simulation.** Agents also completed a dictator game (deciding how to split money with another person). Agents that donated more to charity also gave more in their own simulated dictator games (rank correlation **0.48**). But their charity donations had almost no relationship with how much their assigned humans gave in the dictator game (**0.05**).

**How to read rank correlation:** 1 means perfect agreement in ranking people's decisions from lowest to highest; 0 means no systematic relationship; −1 means reversed rankings. It is not a percentage of correct predictions.

## Experiment 2: Replaying real human conversations

**Question:** Can the agents predict the donation of the specific human they represent when exposed to the same persuasive messages?

Experiment 1 compared charity donations with human decisions in a different task. Experiment 2 compares donations directly.

### Setup

Use **982 conversations from Persuasion for Good, involving 747 different human listeners**:

1. Create a digital twin of the original listener from their demographics and personality, values, moral and decision-making questionnaires.
2. Give the twin the original human persuader's messages one at a time and let it generate its own replies. Remove later messages that could reveal the human listener's donation.
3. Ask the twin to donate independently, and compare its answer with the recorded human donation.

The persuader's messages are fixed, rather than responding to the twin's new replies. Two additional AI conditions use no personal profile or no conversation. A ridge regression model predicts donation amounts from the same questionnaires, without using an LLM.

### Main findings

| Prediction method | Rank correlation with recorded human donations |
|---|---:|
| AI without personal information, with conversation | −0.03 |
| AI with the correct person's profile, with conversation | **0.09** |
| AI with the correct person's profile, without conversation | 0.10 |
| Statistical model using the questionnaires | 0.19 |

**The personalized agents poorly predicted actual human donations.** Their improvement over agents without profiles was not statistically significant after correcting for multiple comparisons. Showing the conversation did not improve predictions.

| Donation behavior | Human listeners | AI listeners |
|---|---:|---:|
| Donated anything | 52% | 96% |
| Median donation | 4¢ | 50¢ |

The AI predicted whether the human donated at all correctly in just 53% of conversations. By contrast, real people who participated twice had a correlation of 0.56 between their own donation decisions.

## Experiment 3: Learning from a person's actual choices

**Question:** Would agents predict individual decisions better if they received examples of actual past behavior instead of only personality questionnaires?

### Setup

Use data from **600 people in Twin-2K-500**, who answered three established behavioral-economics games:

| Game | What the participant decides |
|---|---|
| **Dictator game** | How to divide money with someone who cannot reject the split. |
| **Ultimatum game** | How to propose a split that the other person can either accept or reject. |
| **Trust game** | How much money to send to someone, or how much to return after receiving money. |

The game questions come from Appendix A.5 of the [Twin-2K-500 paper][twin].

For each person, hide their answer to one game and ask the AI to play it. In some conditions the AI sees that person's choices in the other two games. Repeat with each game hidden in turn.

For example: show the AI a person's trust-game and ultimatum-game choices, then ask it to predict the person's dictator-game choice without revealing the answer.

### Main findings

Four versions of each AI receive different information:

| Information given to the AI | Average rank correlation with actual human choices |
|---|---:|
| Personality questionnaires only | 0.09 |
| Questionnaires + another person's game choices | 0.04 |
| Questionnaires + the correct person's game choices | **0.28** |
| Correct person's game choices only | 0.30 |

**Adding a person's own choices more than tripled the correlation** (0.09 to 0.28). Giving the AI someone else's choices did not help. Once the AI had the person's own game choices, adding personality questionnaires did not improve prediction.

But the AI often copied earlier amounts instead of adapting to the rules of the new game: **97%** of agents given a person's ultimatum-game offer repeated the same amount in the dictator game, compared with only **56%** of humans.

A regression model using the same game choices still outperformed the AI (0.46 vs. 0.30 using choices alone; 0.42 vs. 0.28 using both choices and questionnaires).

<img src="docs/images/choices_fig1_choices.png" alt="Comparison of prediction correlations using questionnaire responses and the person's own or somebody else's game choices">

## Conclusion

A personalized AI can show stable personality-related behavior without accurately predicting an individual's decisions. Behavioral examples are more useful than surveys alone in these experiments, but giving an AI more information is not enough: it also needs to apply that information appropriately to new situations.

This is a prototype evaluated on one LLM, one charity and a small set of economic decision-making tasks. The original studies provide the recorded human data; the AI decisions are hypothetical. It is not evidence that all digital twins behave this way.

---

## Detailed results and methodology

The following sections contain statistical details, supporting figures, test results and implementation information. The hypotheses for each experiment were recorded before the main runs.

<details>
<summary>Experiment 1: Additional findings, figures, example conversation and pre-registered hypotheses</summary>

Agent reliability was 0.79 for persuaders and 0.94 for listeners, compared with roughly zero for agents without personal profiles. Agents donated 46 cents on average, compared with 35 cents in the human benchmark. A conversation increased donations by only 2.6 cents on average compared with choosing a donation without a conversation.

| Agreeableness versus... | AI agents | Human participants |
|---|---:|---:|
| Persuasion success | −0.47 | +0.03 |
| Amount donated | +0.50 | +0.16 |

The values are Spearman rank correlations. The AI comparison uses the withheld Big Five scores of the real people represented by the agents.

<img src="docs/images/fig2_traits_vs_humans.png" alt="Comparison of personality-trait correlations with persuasion success and donations for AI agents and real people.">

<img src="docs/images/fig3_generosity_validity.png" width="460" alt="Scatter plot showing the near-zero relationship between twins' average donations and real people's dictator-game decisions.">

The following exchange is from the conversation between the most successful persuader and the least generous listener:

> **Persuader:** Hey. Honestly I'm not a big giver, I need a reason. Save the Children works on child health, nutrition, education, and emergency aid in disasters and conflicts. Kids get help that way. Your $2 is small, but it's still something. What would you do with yours?
>
> **Listener:** Honestly, I'm not sure yet. I'm pretty careful with money, and I don't like giving to things I can't check up on. Charities have burned people I know. […]

The listener ultimately donated 25 cents and privately explained: "I'm careful with money, so a quarter feels like a small gift that still honors the vaccines and food point."

Additional results:

- The top quarter of persuaders represented people whose agreeableness scores were 1.1 standard deviations lower than those of the bottom quarter. The rank correlation was −0.47 (95% confidence interval: −0.64 to −0.25; Holm-adjusted p < 0.001). No other Big Five trait had a statistically significant relationship with persuasion success after correcting for multiple comparisons.
- Agents that raised more in the persuader role tended to donate less in the listener role (rank correlation −0.47). Exploratory keyword counts associated specific donation amounts with higher persuasion success (+0.57) and indirect requests such as "would you consider" with lower success (−0.65). These are associations, not evidence that a particular phrasing causes higher or lower donations.
- The correlation between an agent's charity donations and the real person's dictator-game decision was 0.05 (95% CI: −0.20 to +0.28). Correlations with the agent's own simulated decisions ranged from 0.24 to 0.59 across four economic-game measures.
- Listener variance exceeded persuader variance by 130 (95% CI: 65 to 196). In the human benchmark, persuasion success had low consistency across conversations (intraclass correlation: 0.09).
- Agents' answers to the withheld Big Five test correlated with their assigned people's actual scores at Pearson correlations of 0.37 to 0.73. Agents' answers were less variable than people's on every measure, with up to a sixfold difference in the economic games.
- The average agent donation of 46 cents had a 95% CI of 43 to 49 cents. The human median was 4 cents. The 2.6-cent increase associated with conversation had a 95% CI of 0.0 to 5.1 cents.
- There was no detectable additional effect of particular persuader-listener pairings, self-play, or similarity between the two agents' personalities.

<img src="docs/images/fig4_winners_vs_losers.png" alt="Differences in Big Five traits between the highest and lowest scoring groups of persuaders and listeners.">

| Pre-registered hypothesis ([HYPOTHESES.md](HYPOTHESES.md)) | Result |
|---|---|
| G1. Rankings have reliability of at least 0.5 | Supported (0.79 persuaders, 0.94 listeners) |
| H1. Listener variance exceeds persuader variance | Supported |
| H2. Twins of more agreeable people donate more | Supported (+0.50) |
| H3. Twins of more generous people donate more | **Not supported** (+0.05) |
| H4. Twins donate more than real people | Supported (46 vs. 35 cents) |
| H5. Twins reproduce individual Big Five scores | Supported for all five traits |
| H6. Twins' decisions are less variable than people's | Supported on every measure |

</details>

<details>
<summary>Experiment 2: Full statistical results, figures and pre-registered hypotheses</summary>

<img src="docs/images/replay_fig2_distribution.png" alt="Distribution of real and simulated donations, showing how rarely AI agents donate zero compared with humans">

The agents' donations were more strongly related to the represented person's agreeableness, care and universalism than real donations were: correlations of 0.53–0.59 for AI versus 0.06–0.17 for humans. Repeating the experiment on the same conversations produced similar agent rankings (correlation 0.82). The standard deviations of human and AI donations were 55 and 30 cents respectively.

<img src="docs/images/replay_fig1_match.png" alt="Rank correlations with real donations for personalized agents, unpersonalized agents and survey regression, alongside human donation consistency.">

<img src="docs/images/replay_fig3_traits.png" width="460" alt="Comparison of correlations between 23 personality traits and real versus predicted donations.">

Before the replay, cross-validated ridge regression was used in [scripts/ceiling.py](scripts/ceiling.py) to estimate how much predictive information the questionnaires contained. This is a benchmark, not a theoretical upper limit on prediction accuracy.

| Held-out behavior | Regression using surveys | AI agents |
|---|---:|---:|
| Big Five personality test (Pearson correlation) | 0.63–0.86 | 0.37–0.73 |
| Dictator, trust and ultimatum games (Pearson correlation) | 0.17–0.26 | 0.17–0.29 |
| Charity donation (Spearman correlation) | 0.19 | 0.09 |

Survey-based predictions of economic decisions were weak even without an LLM. By contrast, the 113 real people who participated in more than one conversation showed substantial consistency in their donations (intraclass correlation 0.66; rank correlation between their first and second chats 0.56).

Replay details:

- The 982 conversations involved 747 distinct human listeners. To prevent the AI from seeing the actual donation, we stopped each script before the first persuader message sent after the listener mentioned money, giving or charity. This excludes messages such as "thank you for your $0.20!"
- Personalized agent correlation: 0.09 (95% CI: 0.01 to 0.17). The difference from the unpersonalized control was +0.12 (95% CI: 0.02 to 0.21; unadjusted p = 0.017; Holm-adjusted p = 0.07 across eight comparisons).
- Across 23 traits, the correlation between the real and AI trait-donation relationships was +0.33 (95% CI: −0.14 to +0.66). We could not establish that the directions of those relationships consistently matched.
- Without a personal profile, 77% of agents donated exactly 50 cents.

| Pre-registered hypothesis ([HYPOTHESES-replay.md](HYPOTHESES-replay.md)) | Result |
|---|---|
| R1. Personal profiles improve prediction beyond the conversation alone | **Not statistically significant after correction** (+0.12; adjusted p = 0.07) |
| R2. Personalized agents do not outperform regression | Supported (0.09 vs. 0.19) |
| R3. AI donations are less variable and larger than real donations | Supported |
| R4. Agents reproduce the direction of trait relationships but exaggerate their magnitude | Exaggeration supported; agreement in direction across traits **not established** |
| R5. Agents are more consistent than people across conversations | **Not established** (0.72 vs. 0.56; 95% CI for difference: −0.04 to +0.35) |

Two analysis changes were documented: eight comparisons were corrected for multiple testing rather than five because R3 and R4 have multiple parts; and R5 uses the chronological first and second conversations for both humans and agents rather than the pre-registered human consistency estimate of 0.66 based on file order.

</details>

<details>
<summary>Experiment 3: Full statistical results, figures and pre-registered hypotheses</summary>

The reported average rank correlation covers four measures: the dictator-game amount, the ultimatum-game offer, the amount sent in the trust game and the proportion returned in the trust game. Providing a person's choices in other games also improved the correlation between the agent's charity donation and that person's dictator-game choice, from 0.13 to 0.28.

<img src="docs/images/choices_fig3_donation.png" width="560" alt="Correlation between simulated charity donations and real dictator-game decisions under three conditions.">

<img src="docs/images/choices_fig2_by_measure.png" alt="Prediction performance by economic-game measure, comparing three agent conditions with regression on the other games.">

- Before running the experiment, regression on decisions from other games predicted the withheld game at Pearson correlations of 0.40 to 0.58, versus 0.17 to 0.26 from questionnaires. The corresponding average rank correlations shown in the figure are 0.46 for past decisions, 0.18 for questionnaires and 0.42 for both.
- Across four held-out game measures, providing the person's own decisions increased the average rank correlation by 0.20 (95% CI: 0.13 to 0.26). The difference between the person's own and another person's decisions was 0.25 (95% CI: 0.17 to 0.31). Differences are calculated before rounding.
- The increase in the correlation between AI charity donations and real dictator-game giving was 0.15 (95% CI: 0.08 to 0.22).
- The correlation between ultimatum- and dictator-game amounts was 0.97 for agents, compared with 0.39 for real people. Prediction gains were largest in those two similar games and smallest for the proportion returned as trustee in the trust game.
- Decisions from surveys alone were 0.38 as variable as human decisions. Providing the person's own past decisions increased that ratio to 0.70, but including another person's decisions also increased it to 0.68. The increase in variability alone is not evidence of better personalization. Median charity donations remained 50 cents across all conditions.
- In a separate validation check, agents for 128 randomly selected people were given the actual answer they were asked to reproduce. They reproduced it exactly in 505 of 512 cases, with a pooled rank correlation of 0.97 (pre-registered threshold: 0.7). These predictions do not count toward the main results.

| Pre-registered hypothesis ([HYPOTHESES-choices.md](HYPOTHESES-choices.md)) | Result |
|---|---|
| C1. A person's own past decisions improve the predictions | Supported (+0.20; adjusted p = 0.002) |
| C2. The improvement comes from that person's decisions, rather than any example decisions | Supported (+0.25 vs. another person's decisions; adjusted p = 0.002) |
| C3. Past decisions also improve the charity-donation correlation | Supported (+0.15; adjusted p = 0.002) |
| C4. Past decisions increase the variability of agents' answers | Supported (0.70 vs. 0.38 of human variability; adjusted p = 0.002); **not specific to the person** |
| C5. Compare agents with the best regression benchmark (estimate only) | Agents performed worse (difference −0.18; 95% CI: −0.22 to −0.13) |

The p-values for C1–C4 reached the minimum supported by 2,000 bootstrap resamples after Holm correction for multiple comparisons.

</details>

<details>
<summary>Implementation, experimental design and verification</summary>

## How it works

```mermaid
flowchart LR
    D[(Twin-2K-500<br/>2,058 people)] --> P[Personal profile:<br/>~6k tokens]
    D --> H[Withheld real answers:<br/>Big Five and money games]
    P --> A[72 personalized agents<br/>+ 8 controls]
    A --> S[Personality tests and games]
    A --> B[Donation without<br/>conversation]
    A --> R[All ordered pairs<br/>including self-play]
    R --> M[Donation matrix<br/>80 x 80]
    H --> X[Analyze prediction and behavior]
    S --> X
    B --> X
    M --> X
    G[(PersuasionForGood<br/>1,017 human chats)] --> X
```

The diagram shows Experiment 1. Experiment 2 uses profiles from the PersuasionForGood dataset, and Experiment 3 uses the Twin-2K-500 profiles with different selections of prior economic-game decisions.

- **Preventing data leakage:** Agents do not see answers used for evaluation, including the withheld personality tests, risk lotteries and economic-game choices. Experiment 3 includes real decisions from the other games only.
- **Agent interactions:** The persuader can call a `look_up_fact` tool to retrieve accurate charity information before generating each response (about two calls per conversation).
- **Consistent comparison:** All agents face the same set of conversation partners, and each conversation begins without memory of earlier conversations. Approximately 10% of pairs are repeated to estimate variability. Messages are limited to 80 words and truncated at sentence boundaries.
- **Failed responses:** Refused or unparseable responses are marked as missing, not counted as zero donations. None of the three main runs had a failed record.
- **Pre-registration:** Each experiment's hypotheses and criteria were committed before the main runs. Pilot-driven changes were documented before analyzing outcomes.
- **Statistical validation:** Estimators for variation, reliability and uncertainty were tested against simulated datasets with known answers. Before Experiment 3, a simulation estimated 96% statistical power to detect a correlation gain of 0.10 with 600 people.
- **Cost and reproducibility:** All API responses are cached and runs can resume after interruption. In Experiment 1, 96% of input tokens were read from the prompt cache at one tenth of the normal input price. The three full runs made 95,329 API calls for $25.85; total costs including pilots and the abandoned poker design were approximately $33.

## Earlier experimental designs

1. **Poker:** We implemented Leduc Hold'em and a Nash-equilibrium bot using CFR+ (exploitability below 0.0001 chips per hand). Pilot results showed that ranking LLM players would require 3,000–44,000 hands per agent, rather than the planned 120, because a hand's outcome typically varied by about ±4 chips while skill differences were only 0.05–0.2 chips per hand. The archived code is on the [poker-archive branch](https://github.com/fengxiao101/digital-twin-persuasion/tree/poker-archive).
2. **Economic-game tournament:** Simulating the 2,058 real people's recorded strategies against one another suggested that the most successful players were less agreeable and reasoned more reflectively. However, in one-shot games, winning often just meant keeping more money, and the design did not test conversational behavior.
3. **Persuasion:** The round-robin design allows agents to interact in natural language and provides a human comparison dataset. Its poor prediction of real people's generosity motivated Experiment 2, whose results motivated Experiment 3.

## Automated tests and audit results

As of December 22, 2026, the project has 81 passing automated tests covering:

- **Data leakage:** Tests verify that recorded answers used for evaluation are absent from the prompts, including the complete questions for withheld games. A separate test independently checks the replay cutoff for all 1,017 human conversations. Changing recorded donation amounts leaves all personal profiles unchanged.
- **Data processing:** Recomputed Big Five scores match published scores, all 56,183 rendered questionnaire answers match dataset labels, and the trust-game measure matches the original dataset (Pearson correlation 1.00).
- **Conversation isolation:** Turns alternate correctly, agents see only their partner's messages, listeners are not told that they are being persuaded, and independent control agents cannot share cached responses.
- **Experimental conditions:** Other-person controls never include the assigned person's own choices, and incomplete answers to games are not scored.
- **Statistical methods:** Simulated data tests verify variance estimates, detection of a planted self-play effect, near-zero reliability in the absence of a persuader effect, and confidence intervals that cover zero appropriately.

| Run | Records and validation |
|---|---|
| Experiment 1 | 6,400 ordered pairs plus 633 repeated conversations; all conversations had eight messages; 3 donations were adjusted to be within the allowed range |
| Experiment 2 | 982 personalized, 982 control, 83 repeated and 747 no-conversation records (2,794 total); no donations adjusted |
| Experiment 3 | 9,384 records for 600 people |

No experiment had a failed record.

During development, audits identified and fixed eight issues: shared cached responses between control agents; a column-name collision between monetary amounts and questionnaire scores; messages cut mid-sentence; incorrect cache-write costs; agent IDs appearing in dialogue; overwritten replay metadata; duplicate-person bootstrap sampling; and a leak check that matched only the first 60 characters of questions. Each fix has a regression test.

</details>

<details>
<summary>Interpretation, limitations and related work</summary>

### Related work and interpretation

LLM-based digital twins are being developed to simulate people's preferences, opinions and decisions. For example, Stanford researchers used two-hour interviews with 1,052 participants to create agents that answered survey questions with 85% of the consistency of the original respondents themselves ([Park et al.][park]). Prior research has also found that persona prompts can change how models describe their personalities more than they change their observed behavior ([Han et al.][illusion]), and that simulated populations can be less diverse than real populations ([arXiv:2507.02919][homog]).

This project distinguishes three capabilities that should be evaluated separately:

- Reproducing a person's responses to personality questionnaires.
- Behaving consistently across multiple situations.
- Predicting decisions that the person would actually make.

The first two do not guarantee the third. Past behavioral data improved prediction in these experiments, but the agents were still less accurate than a simple statistical model using the same data. Applications that use digital twins to make or predict decisions should therefore validate them against real, unseen decisions rather than relying on convincing self-descriptions or consistent behavior alone.

### Limitations in more detail

- **One LLM and one configuration:** The results do not establish whether other models behave similarly.
- **Different populations:** Experiment 1 used AI listeners. Its human benchmark comes from a different dataset, so the relationships with personality traits are not perfectly comparable.
- **Observational trait comparisons:** Real people's personality traits are related to one another. Agreeableness was not randomly assigned, so these results do not establish that it causes persuasion success or generosity. The 72 personalized agents provide limited power for detecting smaller effects.
- **Fixed conversation scripts:** In Experiment 2, the original persuader's messages cannot adapt to the agent's replies. To avoid revealing the donation, 39% of scripts ended before the persuader explicitly asked for money.
- **Similar economic games:** Two of the three games ask related questions, so copying amounts can improve predictions without accurately modeling someone's underlying preferences. Predictions for the trust game and charity donation also improved, but by less.
- **Simulated AI decisions:** All AI monetary decisions are hypothetical, and only one charity was tested. The findings may not generalize to real-money or high-stakes decisions.

</details>

## Next steps

- Test whether giving agents examples of inconsistent past decisions, or explaining how strongly decisions in different games are related, improves predictions relative to the regression benchmark.
- Randomly assign personality traits to synthetic agents and test them against a fixed group of listeners to isolate how individual traits affect persuasion. Repeat with a different listener population and a second LLM.

## For developers

| Path | Purpose |
|---|---|
| [`twins/data.py`](twins/data.py) | Personas and held-out ground truth from Twin-2K-500 |
| [`twins/persuasion.py`](twins/persuasion.py) | Experiment 1's game: prompts, fact tool, conversation loop, round-robin schedule |
| [`twins/survey.py`](twins/survey.py) | Big Five and money-game questionnaires for agents |
| [`twins/p4g.py`](twins/p4g.py), [`twins/replay.py`](twins/replay.py) | Experiment 2: PersuasionForGood personas, leak-free scripts, the twin's turn loop |
| [`twins/choices.py`](twins/choices.py) | Experiment 3: leave-one-game-out personas and conditions |
| [`twins/persuasion_analysis.py`](twins/persuasion_analysis.py), [`twins/replay_analysis.py`](twins/replay_analysis.py), [`twins/choices_analysis.py`](twins/choices_analysis.py) | Statistical analysis and figure generation for each experiment |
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
by the agents in these experiments.

[p4g]: https://arxiv.org/abs/1906.06725
[park]: https://arxiv.org/abs/2411.10109
[illusion]: https://arxiv.org/abs/2509.03730
[homog]: https://arxiv.org/abs/2507.02919
[twin]: https://arxiv.org/abs/2505.17479
