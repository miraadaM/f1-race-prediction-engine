# What worked and where the engine failed

## A strong baseline can win the comparison

The validation score was 4.119 for qualifying and 4.145 for Huber gradient boosting. The latter had lower winner log loss and podium Brier loss on validation. Its larger order MAE outweighed those gains under the chosen weights. Logistic classification ranked the validation field with slightly smaller MAE than qualifying but allocated less probability to the eventual winners. Using a different decision rule would answer a different question.

In the held-out races, the qualifying baseline and pairwise ranker both chose 13 winners. Their log losses were 1.250 and 1.034. Hit rate considers only the favorite. Log loss rewards putting meaningful probability on the actual winner even when that driver was the second or third choice. The logistic model had the best test composite score, 4.170. It remains a challenger because the choice was made on earlier seasons.

## Where the errors came from

The three largest qualifying errors were Canada (5.27 positions), Monaco (5.09) and Azerbaijan (5.00). They had six, seven and seven non-finishes respectively. Across all 462 test entries the qualifying baseline missed by 5.85 places for non-finishers and 2.75 for finishers. This comparison uses status only after prediction. A post-race failure flag would leak the very event we want to forecast.

![Held-out error distributions and reliability plots](figures/diagnostics.png)

The baseline gave pole a 59.3% win probability on each complete 22-car grid. Pole won 61.9% of those races. Agreement at one probability level offers little reassurance elsewhere. The fitted distribution gave front runners almost certain top-ten finishes, yielding a top-ten log loss of 1.683 despite a top-ten F1 of 0.762. A temperature learned from winners alone cannot represent all sources of tail risk. The [bin counts](calibration.csv) show why the rare-probability estimates need caution.

A separate development diagnostic compared a regularized non-finish classifier with training prevalence. Brier loss worsened from 0.1009 to 0.1025 in 2024 and improved from 0.1086 to 0.1064 in 2025. Given this instability, the main engine uses lagged reliability features and publishes no separate DNF probability. See [reliability.csv](reliability.csv).

## What the learned models use

The three largest mean absolute Gradient Boosting contributions were qualifying position (2.383 score units), recent constructor GP points (0.681) and recent driver qualifying position (0.326). The ranker put the same three features first. This is consistent with the development analysis where qualifying and race finish had a pooled Spearman correlation of 0.636. It also suggests that correlated pace and team features can share predictive information.

![Gradient Boosting SHAP summary](figures/shap_summary.png)

For the 2026 Abu Dhabi replay, Gradient Boosting favored Max Verstappen despite fourth in qualifying. Qualifying, team points and recent qualifying form all shifted his score above the training reference. The baseline favored Isack Hadjar. The two models answer the same question with different assumptions about how much past pace should matter.

![Local contribution chart](figures/driver.png)

The SHAP values explain fitted model behavior. They cannot establish what changing a constructor, tire or grid slot would cause. The associations reflect racing strength, selection effects, strategic choices and correlated inputs.

## How much uncertainty remains?

LightGBM had the smallest test MAE, but all paired MAE intervals against qualifying except the recent-mean comparison cover zero. The bootstrap resamples whole races with replacement 10,000 times. It preserves within-race dependence but treats race groups as exchangeable. Serial correlation, one regulation change and only 21 test events restrict generalization. The intervals are descriptive and carry no multiple-comparison correction.
