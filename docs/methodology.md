# From timing data to a distribution over orders

## 1. Define the information set

Index a row by Grand Prix $r$ and driver $i$. The classification target $Y_{ir}$ is the ordinal position published by Jolpica, including the ordering of non-finishers. It is possible to predict a classified position for a car that will retire. Winner, podium and top-ten labels are the events $Y=1$, $Y\leq3$ and $Y\leq10$.

The historical cutoff is scheduled race start minus five minutes in UTC. Live inference uses the earlier of that cutoff and the request time. The pre-race roster comes from published qualifying rows. The calendar uses FastF1 UTC starts where available, with the classification feed as fallback. This mattered in Las Vegas 2024, where the date on one calendar was a day earlier. We matched the FastF1 start to OpenF1's session start. A missing qualifying date fails closed.

The training set comprises complete orders where qualifying and race driver IDs agree and official positions form a permutation. Some qualifying positions repeat. Stable sorting breaks equal scores by the input order, itself ordered by qualifying position then driver ID. This is a deterministic tie policy. No target grid value decides a tie. Restricting evaluation to complete fields creates coverage bias if chaotic weekends are more likely to be excluded. The build retains the incomplete fields for historical inputs and audit.

## 2. Construct the 46 model inputs

The complete contract is in [feature_engineering.py](../src/feature_engineering.py). The Parquet files also contain labels and audit columns. Always pass the explicit feature list to an estimator.

| Family | Construction and trade-off |
|---|---|
| Qualifying | Position, fastest recorded Q1–Q3 lap in seconds, best lap divided by the pole sitter's Q3 time minus one, and the same-session Q1 gap. The pole reference falls back to the pole sitter's fastest time if Q3 is absent. A cross-phase gap can be negative if the weather changes. |
| Teammate | Driver minus teammate for qualifying position and practice gap. Both values must be observed. Negative is faster. |
| Driver | Means over five earlier entries for finish, qualifying, win, podium and non-finish. Add finish standard deviation, mean finish in the last two minus the last five and an expanding mean at the circuit. No rookie results are invented. |
| Constructor | Average both cars' finishes, podium indicators and non-finishes within a race. Sum points within each GP. Shift team-event rows before rolling five events. Compare team mean finish with the current field's mean of prior team form. |
| Standing | Rank active constructors by earlier GP and sprint points in the season, including a completed current sprint. Ties share a rank. This approximates standings and omits countback, separate team deductions and retroactive championship decisions. |
| Circuit | Circuit, driver, constructor and era are categorical. Historical mean absolute grid-to-finish change measures movement, including retirements. Historical non-finish rate and the fraction of prior visits with a full safety-car deployment use one row per event. Virtual safety cars are excluded. |
| Practice | Per-session best lap, relative gap, normalized lap spread, maximum valid speed trap, best relative sector gaps, long-run gap, stint slope and teammate delta. Aggregate session statistics by their median. A practice best is the median of available session bests. |
| Qualifying and sprint timing | Normalized qualifying sectors, qualifying speed trap, sprint finishing position and median sprint-session gap where supported. Sprint qualifying and sprint timing can both contribute to this last pace summary. |
| Environment | Air and track temperature, humidity and rainfall at the latest available pre-race session observation. These measurements have age and do not constitute a race-day forecast. |

For the five-entry mean at start $t$, let $I$ be observed results in the previous five entries. Then $m_t=\sum_{j\in I}Y_j/|I|$ when $|I|>0$. Missing entries reduce the denominator. The order of operations is essential. A row-level shift on a constructor table with two drivers would expose the second driver's teammate result. The implementation reduces each constructor and circuit to a single row per race, shifts, then joins back to both drivers.

Practice filtering drops pit-out laps, times outside 35–240 seconds and laps more than 12% slower than that driver's best in the session. This reduces contamination from slow laps, but can discard changing-condition runs. Long runs require six retained laps on a single dry-compound stint. For lap number $l$ and lap time $T$, the fitted slope in seconds per lap is

$$
\hat b=\frac{\sum(l-\bar l)T}{\sum(l-\bar l)^2}.
$$

The long-run gap compares the median against the fastest stint median among at least three drivers on the same compound in that session. Fuel burn, traffic and track evolution remain confounders. The slope is a degradation proxy. Only pre-race timing is used. Raw OpenF1 position samples are reduced to one qualifying trace per circuit for display and excluded from learning.

Within a training fold the numeric pipeline learns medians, missingness indicators and standardization. Fully missing training variables are retained so dimensions remain stable. Unknown categories map to zero on the one-hot block. Raw data remain nullable. A feature first observed in a later era cannot teach the earlier model how to use it.

## 3. Compare hypotheses on a common scale

Each model supplies a score $f_i$ where larger means a better expected performance.

| Scorer | Hypothesis and cost |
|---|---|
| Qualifying | Use negative qualifying place. Current single-lap pace is a strong, low-variance prior. It cannot adapt to driver-specific reliability. |
| Recent mean | Negate the shifted five-entry mean, using qualifying for a new driver. A trailing mean smooths noise and reacts slowly to a new car. |
| Ridge | Minimize $\sum_i(y_i-x_i^Tw)^2+100\lVert w\rVert_2^2$ with an unpenalized intercept. Negate the forecast. Shrinkage stabilizes correlated form and identity inputs. |
| Logistic | Fit a regularized binary podium model. The log odds $x_i^Tw+b$ provide a score. This targets the front of the field and may distinguish lower finishers poorly. |
| Forest | Average trees fitted on bootstrap samples and random feature subsets. The ensemble captures nonlinearities but tends to pull rare extremes toward the middle. |
| Gradient Boosting | Add shallow trees to follow negative gradients of Huber loss. Its linear tails reduce sensitivity to large retirement errors. |
| XGBoost | Regularized histogram boosting under squared error. Curvature information and shrinkage control the effect of each added tree. |
| LightGBM | Histogram trees grow by gain with limits on depth and leaves. This can capture thresholds quickly on a small dataset, with a risk of fitting season-specific noise. |
| Ranker | XGBoost pairwise ranking sees contiguous GP groups. Label $32-Y$ makes smaller finishing positions more relevant. For a better driver $i$ and worse driver $j$, a representative pair loss is $\log(1+e^{-(f_i-f_j)})$. Learning pair order directly removes the need to guess the distance between retirements. |

Only the pairwise objective learns within-event comparisons directly. The regression and classification challengers fit pointwise losses. All use race-level probability normalization, grouped chronological folds, common race metrics and event-level uncertainty estimates. The comparison evaluates these implementations, rather than proving one problem formulation is universally superior.

## 4. Convert scores into a race

Standardize scores within the known qualifying field and multiply by a positive inverse temperature $\beta$. Set $s_i=\beta(f_i-\bar f)/\max(\operatorname{sd}(f),10^{-8})$. This transformation uses only the current entrants' predictions. A constant field gives equal strengths.

Plackett–Luce chooses the next driver from the remaining set $A$ with probability

$$
P(i\mid A)=\frac{e^{s_i}}{\sum_{j\in A}e^{s_j}}.
$$

At the first step this is the exact win vector. Multiplying successive probabilities defines a distribution over permutations. If driver $j$ beats $i$ with probability $\sigma(s_j-s_i)$, linearity of expectation gives

$$
E[Y_i]=1+\sum_{j\ne i}\sigma(s_j-s_i).
$$

This explains why expected positions are fractional and sum to $n(n+1)/2$. The output order sorts strength, avoiding duplicate rounded positions.

For podium and top ten, stratify 25,000 samples by the first driver, guarantee one draw per possible winner and allocate remaining draws proportionally. For a fixed winner $i$, order everyone else by $s_j+G_j$ with independent standard Gumbel noise. Weight each such permutation by $P(i)/n_i$. Thus $P(\mathrm{win})\le P(\mathrm{podium})\le P(\mathrm{top10})$ for every driver and the race totals are 1, 3 and 10 up to floating-point precision. Monte Carlo error remains for the latter two. A single temperature cannot model correlated collisions, team orders or driver-specific tail risk.

## 5. Keep validation honest

For an evaluation year $y$, fit a preliminary scorer through $y-2$. Use its scores in $y-1$ to choose $\beta\in[0.05,6]$ by minimizing mean winner negative log likelihood. Then refit the scorer through $y-1$ and transfer the temperature. This trades a calibration mismatch after refitting for an extra year of training. All fitted transformations are rebuilt in each fit.

Two Optuna studies use eight seeded trials each, with 3,000 simulated orders per race for tuning. Search over tree count, depth, learning rate and L2 regularization. Trials score 2022 and 2023 only. The resulting settings are compared with the other seven fixed configurations using 2024 and 2025. Tuning-fold predictions are diagnostic because hyperparameters saw both years. The selection and test folds are chronological. The held-out model has no 2026 training labels, though later 2026 forecasts legitimately use earlier 2026 outcomes as history.

## 6. Interpret metrics and explanations

- MAE averages absolute order errors within a race. RMSE takes the square root of the equally weighted mean race squared error. The CSV also reports MAE for fractional expectations.
- Spearman is Pearson correlation of ranks, equal here to correlation of the two complete ordinal vectors. Kendall compares concordant and discordant pairs. Both reward correct relative ordering.
- Winner hit rate is the fraction of first picks that won. Podium accuracy requires an exact unordered set of three. Precision and recall both equal overlap divided by three because the predicted and actual sets have equal size. Their harmonic mean, F1, consequently equals the same number. The same reasoning holds at depths one and ten.
- Winner log loss is $-\log p_{winner}$. Other log losses average binary cross-entropy over entrants. Probabilities are clipped at $10^{-15}$ for logs. Brier loss is the mean squared probability error per entrant. A low per-driver win Brier partly reflects a low base rate. Calibration tables compare observed frequencies with bin-average predictions and report sample counts.
- TreeSHAP decomposes a score as $f(x)=\phi_0+\sum_j\phi_j$. Linear models use centered coefficient contributions. Single-input baselines use the exact difference from their training reference. Verify sums against saved scores before plotting. Encoded categories and missing indicators are separate terms. Standardized score effects are not changes to win probability, which depends on all rivals.

## 7. Leakage audit and remaining risks

| Risk | Control or limitation |
|---|---|
| Target classification changes the roster | Left join results to qualifiers. Only the eligibility audit compares full sets. Never backfill an entrant from the result. |
| Target race timing, weather or pit data | Restrict pre-start tables by session identity, end time and observation time. No race lap, pit or weather input. Race control is reduced to a separate historical label. |
| Same-event teams, standings and safety cars | Aggregate at event grain before lags. Do not use current GP points or current grid. An absent sprint score contributes zero to reconstructed standings and may undercount a missing feed. |
| Missing or corrected session times | Use FastF1 UTC schedule, archived classifications and timestamps. A schedule is not proof of actual release time. A delayed session or post-event correction may affect replay. |
| Coverage bias and unseen categories | Publish excluded events, keep raw nulls, use training-only imputation, and allow new categories. A qualifying-only entrant list is not a guaranteed final starting list. |
| Future label rejection | Tests perturb current and later results, truncate future rows, shuffle raw records, remove a whole race feed and compare live-shaped inputs. They also check the held-out preprocessing boundary. |
| Test reuse | The 2026 period has now been inspected. Any future parameter, calibration or selection-rule change needs a fresh test period. |

For stronger prospective evidence, store immutable acquisition timestamps and publication versions for every qualifying classification, sprint result, schedule amendment and grid change. Score these original snapshots before future races and write their predictions to an append-only log.
