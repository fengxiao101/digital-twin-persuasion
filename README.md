# Digital Twin Persuasion

Can a large language model (LLM) predict how a specific person would behave? This project tests whether AI agents personalized with real people's survey responses can reproduce their decisions about donating and sharing money. It also tests whether examples of past decisions improve predictions.

A **digital twin** is an AI agent prompted with information about a particular person, such as their demographics, personality, values and self-descriptions. Each twin makes decisions independently, and its answers are compared with decisions that the real person made but that the AI was not shown.

## Key findings

Prediction quality is measured primarily using **rank correlation** (Spearman's ρ): 1 means perfect agreement in ranking people's decisions, 0 means no systematic relationship, and −1 means opposite rankings. A correlation of 0.28 is not 28% accuracy. Detailed results also use Pearson correlation (r), which measures linear relationships between numerical values rather than ranks.

- **Agents behaved consistently but rarely reproduced individual differences in generosity.** Across 7,033 AI-to-AI conversations, some agents consistently persuaded others to donate more, while others consistently donated more themselves. However, their donation amounts were almost unrelated to how much money the people they represented actually shared in a separate task.
- **Personality traits were more strongly associated with AI decisions than with human decisions.** Agents representing more agreeable people tended to donate more and were less successful at persuading others. Among real people, agreeableness had a much weaker relationship with donations and almost no relationship with persuasion success.
- **Examples of real decisions improved predictions more than personality surveys did.** Providing examples of a person's choices in other money-sharing games increased the average rank correlation with their actual decisions from **0.09 to 0.28**.
- **A simple statistical model still performed better than the LLM.** When trained on the same past decisions, a regression model achieved a rank correlation of **0.46**. The LLM often predicted the same amount a person had chosen in an earlier game, even when the rules had changed.

All three experiments were completed, with hypotheses recorded before the main runs. This is a research prototype using one model (Claude Haiku 5.5) at one setting. All monetary decisions were hypothetical.

| Experiment | What the AI does | What it is evaluated against | Scale |
|---|---|---|---|
| [1. AI-to-AI persuasion](#study-1-ai-to-ai-persuasion) | Persuades other AI agents to donate and responds to their persuasion attempts | Real people's personality scores and money-sharing decisions | 80 agents, 7,033 conversations |
| [2. Human conversation replay](#study-2-human-conversation-replay) | Responds to messages from a real persuasion conversation and decides how much to donate | The actual donation made in that conversation | 982 conversations, 747 people |
| [3. Past decisions](#study-3-past-decisions) | Predicts a person's decision in one money-sharing game after seeing their decisions in other games | The person's actual decision in the unseen game | 600 people |

## Study 1: AI-to-AI persuasion

### Experiment

Study 1 uses 72 digital twins created from [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), a dataset in which 2,058 Americans answered approximately 500 questions. Each twin received its assigned person's demographics, written self-descriptions and responses to 14 personality and values questionnaires. The person's Big Five personality test responses and economic-game decisions were withheld for evaluation. Eight additional agents received no personal information and served as controls.

All 80 agents took turns persuading one another to donate, using the format of [PersuasionForGood][p4g], a dataset of 1,017 conversations between real people:

1. A persuader tries to convince a listener to donate part of a hypothetical $2 bonus to Save the Children. Each agent sends four messages. The persuader can look up facts about the charity.
2. The listener privately decides how much to donate, from 0 to 200 cents.
3. Persuasion success is measured by the average donation an agent receives from other agents. Listener generosity is measured by its own average donation.

Every ordered pair of agents participated, including self-play. Repeating 633 conversations produced 7,033 conversations in total.

<img src="docs/images/fig1_matrix.png" width="560" alt="80 by 80 donation matrix, with persuaders ranked by average donations raised and listeners ranked by average donations given.">

Each cell shows a donation from one conversation. Rows represent persuaders and columns represent listeners. Donations vary much more depending on which agent is listening than on which agent is persuading.

### Results

**1. Agreeableness was much more strongly associated with AI agents' behavior than with real people's behavior.**

Agents representing people with lower agreeableness scores (people who are generally less cooperative or accommodating) raised more money from other agents. Agents representing more agreeable people tended to donate more. Both relationships were much weaker among the real participants in PersuasionForGood.

| Relationship | AI agents | Real people |
|---|---:|---:|
| Agreeableness and persuasion success | −0.47 | +0.03 |
| Agreeableness and amount donated | +0.50 | +0.16 |

Values are rank correlations. The AI results use the human participants' Big Five scores, which the agents were not shown.

<img src="docs/images/fig2_traits_vs_humans.png" alt="Comparison of personality-trait correlations with persuasion success and donations for AI agents and real people.">

**2. An agent's donation behavior was consistent across tasks, but did not predict the real person's generosity.**

The agents also completed a dictator game, in which they decided how much money to give another person. Agents that donated more during conversations also tended to give more in the dictator game (rank correlation: 0.48). Yet their conversation donations had almost no relationship with how much the real people gave in the dictator game (0.05).

<img src="docs/images/fig3_generosity_validity.png" width="460" alt="Scatter plot showing the near-zero relationship between twins' average donations and real people's dictator-game decisions.">

**3. Agents donated more than real people, and individual agents had consistent tendencies across conversations.**

- Rankings were similar when calculated using two different groups of conversation partners: reliability was 0.79 for persuaders and 0.94 for listeners, compared with roughly zero for agents without personal profiles.
- Differences between listeners explained about five times as much donation variation as differences between persuaders.
- Agents donated an average of 46 cents, compared with 35 cents among real participants. Their decisions also varied less than human decisions.
- Conversations increased donations by only 2.6 cents on average relative to a no-conversation baseline.

<details>
<summary>Example conversation, additional results and pre-registered hypotheses</summary>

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

## Study 2: Human conversation replay

Study 1 compared charity donations in AI conversations with real people's decisions in a different task. Study 2 tests whether agents can reproduce the donation made by a particular person in a real persuasion conversation.

### Experiment

Using 982 conversations from [PersuasionForGood][p4g], we built twins from each real listener's demographics and questionnaire responses about personality, values, moral foundations and decision-making style.

Each twin received the real persuader's messages one at a time, generated its own replies and then chose a donation amount. Its donation was compared with the original human donation. Later messages that might reveal that donation were removed. An agent without personal information received the same messages as a control.

A ridge regression model, a statistical method for learning relationships between survey answers and donation amounts, was trained on the same questionnaire information to provide a benchmark without an LLM.

### Results

**1. The agents' donation predictions had a weak relationship with real donations, and the regression model performed better.**

| Prediction method | Rank correlation with actual donations |
|---|---:|
| Agent without a personal profile, with conversation | −0.03 |
| Personalized agent, with conversation | 0.09 |
| Personalized agent, without conversation | 0.10 |
| Regression using questionnaire responses | 0.19 |

For comparison, real people who donated in multiple conversations had a correlation of 0.56 between their own first and second donations. The survey-based twins were far less predictive than this measure of human consistency.

<img src="docs/images/replay_fig1_match.png" alt="Rank correlations with real donations for personalized agents, unpersonalized agents and survey regression, alongside human donation consistency.">

The personalized agents' improvement over the control did not remain statistically significant after correcting for multiple comparisons. Providing the conversation did not improve the predictions over using the profile alone.

**2. Agents again showed much stronger relationships between personality traits and donations than real people did.**

Agents representing people who scored higher on agreeableness, care and universalism tended to donate substantially more. Their correlations with these traits ranged from 0.53 to 0.59, compared with only 0.06 to 0.17 among the real people.

<img src="docs/images/replay_fig3_traits.png" width="460" alt="Comparison of correlations between 23 personality traits and real versus predicted donations.">

**3. The agents donated much more often than real people.**

| Donation behavior | Real people | AI agents |
|---|---:|---:|
| Median donation | 4 cents | 50 cents |
| Made any donation | 52% | 96% |
| Standard deviation of donations | 55 cents | 30 cents |

In only 53% of conversations did the AI correctly reproduce whether the person donated anything at all. Repeating the experiment on the same conversations produced similar rankings of the agents (correlation 0.82), so the poor predictions were not simply a result of inconsistent model responses.

<img src="docs/images/replay_fig2_distribution.png" alt="Distribution of real and simulated donations. Real donations are often zero, personalized agents usually donate, and agents without profiles frequently donate exactly 50 cents.">

<details>
<summary>Statistical benchmarks, additional results and pre-registered hypotheses</summary>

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

## Study 3: Past decisions

The first two studies found that survey responses were weak predictors of individual economic decisions. Study 3 tests whether giving the agents examples of a person's past behavior makes them better predictors of new decisions.

### Experiment

Study 3 uses responses from 600 people in Twin-2K-500 who participated in three economic games:

- **Dictator game:** Choose how much money to give another participant.
- **Ultimatum game:** Propose how to split money with another participant who can reject the offer.
- **Trust game:** Choose how much money to send or return to another participant.

The experiment withholds each game in turn. The AI can see decisions from the other two games, but not the answer it must predict. Four versions of each agent received different information:

1. Personality questionnaires only.
2. Questionnaires plus the person's own decisions in the other games.
3. Questionnaires plus another person's decisions in the other games (to test whether any examples of decisions help).
4. The person's own decisions in the other games, without questionnaires.

### Results

**1. Providing real past decisions substantially improved predictions of new decisions.**

| Information provided to the AI | Average rank correlation with actual decisions |
|---|---:|
| Questionnaires only | 0.09 |
| Questionnaires + another person's decisions | 0.04 |
| Questionnaires + the person's own decisions | 0.28 |
| The person's own decisions only | 0.30 |

Adding the person's own decisions more than tripled the correlation relative to the questionnaire-only version. Another person's decisions did not produce the same improvement, and the questionnaires provided no evident additional benefit once the agent had examples of the person's actual decisions.

<img src="docs/images/choices_fig1_choices.png" alt="Prediction performance for four sources of personal information and regression models, showing the benefit of the person's own prior decisions.">

**2. Past decisions also helped identify more generous people in a different task.**

The agents also chose a charity donation without a conversation. They were not shown their assigned person's dictator-game decision. The correlation between AI donations and the person's actual dictator-game giving increased from 0.13 with questionnaires alone to 0.28 with questionnaires and their decisions in the other two games. With another person's decisions, the correlation was 0.11.

<img src="docs/images/choices_fig3_donation.png" width="560" alt="Correlation between simulated charity donations and real dictator-game decisions under three conditions.">

**3. The AI tended to repeat previous decisions instead of adjusting them to the new situation.**

A regression model trained on the same past decisions achieved an average rank correlation of 0.46, compared with 0.28 for the agents that received both surveys and past decisions.

For example, when shown a real person's ultimatum-game offer, agents gave exactly the same amount in the dictator game in **97%** of cases. Only **56%** of real people gave the same amount in both games. The LLM benefited from previous decisions but often applied them too literally.

<img src="docs/images/choices_fig2_by_measure.png" alt="Prediction performance by economic-game measure, comparing the four agent conditions with regression.">

<details>
<summary>Statistical benchmarks, additional results and pre-registered hypotheses</summary>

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

## Why these results matter

LLM-based digital twins are being developed to simulate people's preferences, opinions and decisions. For example, Stanford researchers used two-hour interviews with 1,052 participants to create agents that answered survey questions with 85% of the consistency of the original respondents themselves ([Park et al.][park]). Prior research has also found that persona prompts can change how models describe their personalities more than they change their observed behavior ([Han et al.][illusion]), and that simulated populations can be less diverse than real populations ([arXiv:2507.02919][homog]).

This project distinguishes three capabilities that should be evaluated separately:

- Reproducing a person's responses to personality questionnaires.
- Behaving consistently across multiple situations.
- Predicting decisions that the person would actually make.

The first two do not guarantee the third. Past behavioral data improved prediction in these experiments, but the agents were still less accurate than a simple statistical model using the same data. Applications that use digital twins to make or predict decisions should therefore validate them against real, unseen decisions rather than relying on convincing self-descriptions or consistent behavior alone.

### Limitations

- **One LLM and one configuration:** The results do not establish whether other models behave similarly.
- **Different populations:** Study 1 used AI listeners. Its human benchmark comes from a different dataset, so the relationships with personality traits are not perfectly comparable.
- **Observational trait comparisons:** Real people's personality traits are related to one another. Agreeableness was not randomly assigned, so these results do not establish that it causes persuasion success or generosity. The 72 personalized agents provide limited power for detecting smaller effects.
- **Fixed conversation scripts:** In Study 2, the original persuader's messages cannot adapt to the agent's replies. To avoid revealing the donation, 39% of scripts ended before the persuader explicitly asked for money.
- **Similar economic games:** Two of the three games ask related questions, so copying amounts can improve predictions without accurately modeling someone's underlying preferences. Predictions for the trust game and charity donation also improved, but by less.
- **Hypothetical decisions:** All amounts are simulated, and only one charity was tested. The findings may not generalize to real-money or high-stakes decisions.

<details>
<summary>Implementation, experimental design and validation</summary>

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

The diagram shows Study 1. Study 2 uses profiles from the PersuasionForGood dataset, and Study 3 uses the Twin-2K-500 profiles with different selections of prior economic-game decisions.

- **Preventing data leakage:** Agents do not see answers used for evaluation, including the withheld personality tests, risk lotteries and economic-game choices. Study 3 includes real decisions from the other games only.
- **Agent interactions:** The persuader can call a `look_up_fact` tool to retrieve accurate charity information before generating each response (about two calls per conversation).
- **Consistent comparison:** All agents face the same set of conversation partners, and each conversation begins without memory of earlier conversations. Approximately 10% of pairs are repeated to estimate variability. Messages are limited to 80 words and truncated at sentence boundaries.
- **Failed responses:** Refused or unparseable responses are marked as missing, not counted as zero donations. None of the three main runs had a failed record.
- **Pre-registration:** Each study's hypotheses and criteria were committed before the main runs. Pilot-driven changes were documented before analyzing outcomes.
- **Statistical validation:** Estimators for variation, reliability and uncertainty were tested against simulated datasets with known answers. Before Study 3, a simulation estimated 96% statistical power to detect a correlation gain of 0.10 with 600 people.
- **Cost and reproducibility:** All API responses are cached and runs can resume after interruption. In Study 1, 96% of input tokens were read from the prompt cache at one tenth of the normal input price. The three full runs made 95,329 API calls for $25.85; total costs including pilots and the abandoned poker design were approximately $33.

## Earlier experimental designs

1. **Poker:** We implemented Leduc Hold'em and a Nash-equilibrium bot using CFR+ (exploitability below 0.0001 chips per hand). Pilot results showed that ranking LLM players would require 3,000–44,000 hands per agent, rather than the planned 120, because a hand's outcome typically varied by about ±4 chips while skill differences were only 0.05–0.2 chips per hand. The archived code is on the [poker-archive branch](https://github.com/fengxiao101/digital-twin-persuasion/tree/poker-archive).
2. **Economic-game tournament:** Simulating the 2,058 real people's recorded strategies against one another suggested that the most successful players were less agreeable and reasoned more reflectively. However, in one-shot games, winning often just meant keeping more money, and the design did not test conversational behavior.
3. **Persuasion:** The round-robin design allows agents to interact in natural language and provides a human comparison dataset. Its poor prediction of real people's generosity motivated Study 2, whose results motivated Study 3.

## Automated tests and audit results

As of December 19, 2026, the project reported 73 passing automated tests covering:

- **Data leakage:** Tests verify that recorded answers used for evaluation are absent from the prompts, including the complete questions for withheld games. A separate test independently checks the replay cutoff for all 1,017 human conversations. Changing recorded donation amounts leaves all personal profiles unchanged.
- **Data processing:** Recomputed Big Five scores match published scores, all 56,183 rendered questionnaire answers match dataset labels, and the trust-game measure matches the original dataset (Pearson correlation 1.00).
- **Conversation isolation:** Turns alternate correctly, agents see only their partner's messages, listeners are not told that they are being persuaded, and independent control agents cannot share cached responses.
- **Experimental conditions:** Other-person controls never include the assigned person's own choices, and incomplete answers to games are not scored.
- **Statistical methods:** Simulated data tests verify variance estimates, detection of a planted self-play effect, near-zero reliability in the absence of a persuader effect, and confidence intervals that cover zero appropriately.

| Run | Records and validation |
|---|---|
| Study 1 | 6,400 ordered pairs plus 633 repeated conversations; all conversations had eight messages; 3 donations were adjusted to be within the allowed range |
| Study 2 | 982 personalized, 982 control, 83 repeated and 747 no-conversation records (2,794 total); no donations adjusted |
| Study 3 | 9,384 records for 600 people |

No study had a failed record.

During development, audits identified and fixed eight issues: shared cached responses between control agents; a column-name collision between monetary amounts and questionnaire scores; messages cut mid-sentence; incorrect cache-write costs; agent IDs appearing in dialogue; overwritten replay metadata; duplicate-person bootstrap sampling; and a leak check that matched only the first 60 characters of questions. Each fix has a regression test.

</details>

## Next steps

- Test whether giving agents examples of inconsistent past decisions, or explaining how strongly decisions in different games are related, improves predictions relative to the regression benchmark.
- Randomly assign personality traits to synthetic agents and test them against a fixed group of listeners to isolate how individual traits affect persuasion. Repeat with a different listener population and a second LLM.

## For developers

| Path | Purpose |
|---|---|
| [`twins/data.py`](twins/data.py) | Personas and held-out ground truth from Twin-2K-500 |
| [`twins/persuasion.py`](twins/persuasion.py) | Study 1's game: prompts, fact tool, conversation loop, round-robin schedule |
| [`twins/survey.py`](twins/survey.py) | Big Five and money-game questionnaires for agents |
| [`twins/p4g.py`](twins/p4g.py), [`twins/replay.py`](twins/replay.py) | Study 2: PersuasionForGood personas, leak-free scripts, the twin's turn loop |
| [`twins/choices.py`](twins/choices.py) | Study 3: leave-one-game-out personas and conditions |
| [`twins/persuasion_analysis.py`](twins/persuasion_analysis.py), [`twins/replay_analysis.py`](twins/replay_analysis.py), [`twins/choices_analysis.py`](twins/choices_analysis.py) | Statistical analysis and figure generation for each study |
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
