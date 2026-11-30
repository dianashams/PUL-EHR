# Why current PU methods miss prevalence — and the next step

Diana Shamsutdinova, King's College London · last updated 30 November 2026

A PDF version is in this folder: [01_why_current_PU_methods_miss_prevalence.pdf](01_why_current_PU_methods_miss_prevalence.pdf).

## The problem: the record gives a ranking, not a count

In our pilot simulations, no established positive–unlabelled (PU) method recovered true prevalence reliably at 3–10%; estimates ranged from half to 17 times the truth. This matters for learning disability and autism, where recorded prevalence in UK primary care sits well below expected rates.

Write y for true status, s for being recorded, f(x) = P(y=1 | x) for the outcome model and e(x) = P(s=1 | y=1, x) for the recording (labelling) probability. The data only show the product:

$$
P(s=1 \mid x) \;=\; e(x)\, f(x), \qquad \pi = \mathbb{E}[f(X)], \qquad \Pr(s=1) = \mathbb{E}[e(X)\,f(X)]
$$

Any pair f·k and e/k (with e/k ≤ 1) fits the recorded data equally well. So the true prevalence π is not identified from the record alone; every method has to bring in an assumption that pins down the split between f and e.

## How existing methods pin down prevalence

Each method fixes the recording mechanism e(x) by assumption, then reads prevalence off the fitted model.

| Method | Assumption on recording e(x) | How prevalence is obtained |
| --- | --- | --- |
| Naive (NTC: logistic regression on s) | All cases recorded, e = 1 | Recorded rate |
| Elkan & Noto (2008); KM2 (Ramaswamy et al. 2016) | SCAR: e(x) = c, a constant | Estimate c, then π = Pr(s=1) / c |
| Modified LR (Jaskie et al. 2019) | SCAR, with a logistic shape for P(s=1 \| x) | c read from the fitted upper asymptote |
| SAR-EM (Bekker et al. 2019) | SAR: e depends on named propensity variables xₑ only | EM, then π = mean of f(x) |
| LBE (Gong et al. 2021) | SAR: e(x) = σ(θ₂ᵀx), logistic in all the same features as the classifier | EM with f(x) logistic or a neural network; no class prior supplied; π = mean of fitted f(x) |
| JERM (Rejchel, Teisseyre & Mielniczuk 2024) | SAR, double logistic: f(x) = σ(βᵀx), e(x) = σ(γᵀx), with ‖β‖₁ > ‖γ‖₁ to tell f and e apart | Joint risk minimised by alternating over β and γ, with 'spies' and a threshold to pick likely positives; π = mean of fitted f(x) |
| PGlin (Gerych et al. 2022) | Recording rises with f(x) (probabilistic gap) | Mean of the fitted f(x) |
| NTC-τMI (Teisseyre et al. 2025) | Threshold chosen by mutual information | None: it classifies, it does not estimate π |

In short:

| Method | SCAR | SAR | Prevalence is targeted | How prevalence can be obtained |
|---|---|---|---|---|
| Naive (NTC) | ✗ | ✗ | ✗ | Recorded rate (a lower bound) |
| Elkan & Noto; KM2 | ✓ | ✗ | ✓ | Pr(s=1) / ĉ |
| Modified LR | ✓ | ✗ | ✓ | Pr(s=1) / ĉ, with ĉ from the fitted upper asymptote |
| SAR-EM | ✓ | ✓ | ✗ | Mean of fitted f(x); needs the recording variables named |
| LBE | ✓ | ✓ | ✗ | Mean of fitted f(x) |
| JERM | ✓ | ✓ | ✗ | Mean of fitted f(x) |
| PGlin | ✗ | ✓ | ✗ | Mean of fitted f(x); only SAR where recording rises with f(x) |
| NTC-τMI | ✓ | ✓ | ✗ | Not designed for it; share above the threshold |
| Pilot alternative PUL (ours) | ✓ | ✓ | ✓ | Range of π kept after the likelihood and validation steps; SAR where recording rises with severity |

The key estimating equations:

$$
\text{SCAR / KM2:}\quad \hat\pi = \frac{\Pr(s=1)}{\hat c}, \qquad \hat\pi_{\mathrm{KM}} = \Pr(s=1) + \{1-\Pr(s=1)\}\,\hat\alpha
$$

$$
\text{Modified LR:}\quad P(s=1\mid x) = \frac{1}{1 + b^2 + e^{-w^\top x}}, \qquad \hat c = \frac{1}{1+\hat b^{2}}, \qquad \hat f(x) = \frac{\hat P(s=1\mid x)}{\hat c}
$$

$$
\text{SAR-EM:}\quad f(x) = \sigma(\beta^\top x),\quad e(x) = \sigma(\gamma^\top x_e), \qquad \Pr(y=1 \mid x, s=0) = \frac{f(x)\{1-e(x)\}}{1 - e(x) f(x)}
$$

Here α̂ is the estimated share of true cases among the unrecorded and σ is the logistic function. Each equation holds only if its assumption on e(x) is right. In EHR data recording depends on severity, age, deprivation and practice, so SCAR fails, and SAR-EM needs the propensity variables named in advance.

## Simulation set-up

The simulation code is in this repository (run\_simulations.py, run\_pilot\_rerun.py, run\_holdout\_simulations.py), with run-level results in results/. Each run draws a synthetic population in which true status y is known, records only some of the true cases (s = 1), and gives every method X and s only. Seeds are fixed per run, so every method sees the same data.

### Predictors and true status

The p predictors mimic a mix of measurements and coded conditions: 10% normal, 10% log-normal, 10% uniform and 70% binary (each binary predictor has its own prevalence, drawn between 5% and 50%). All are standardised to mean 0 and SD 1. Every predictor affects true status; the coefficient vector has a random direction and its length b sets how well x separates cases from non-cases. The intercept is found by bisection so that mean risk equals the target prevalence π.

$$
f(x) = \sigma(\alpha + \beta^\top x), \qquad \beta = b\,\frac{u}{\lVert u \rVert},\; u \sim N(0, I_p), \qquad \tfrac{1}{n}\textstyle\sum_i f(x_i) = \pi, \qquad y_i \sim \mathrm{Bernoulli}\{f(x_i)\}
$$

With b = 1.0 the true model has an AUC of about 0.75; with b = 1.5, about 0.84 (pilot medians).

### Recording scenarios

Only true cases can be recorded. The recording probability e(x) follows one of three regimes; in SAR and SAR2 its intercept a is set so that, among true cases, the mean of e equals c, the share of true cases recorded.

| Scenario | Recording probability among true cases | What it represents |
| --- | --- | --- |
| SCAR | e(x) = c | Recording unrelated to the patient; the assumption behind KM2 and modified LR |
| SAR | e(x) = σ(a + γᵀx₁), x₁ = first third of the predictors, γⱼ \~ N(0, 0.5²) | Recording driven by patient characteristics (such as age, deprivation or practice) but not by severity; SAR-EM's assumption when those predictors are named |
| SAR2 | e(x) = σ{a + 0.75 logit f(x) + 0.25 γᵀx₁} | Recording rises mostly with true risk (severity), plus other drivers; closest to the latent-severity assumption |

$$
s_i = y_i \cdot \mathrm{Bernoulli}\{e(x_i)\}, \qquad \mathbb{E}[e(X) \mid y = 1] = c
$$

### Pilot comparison of existing methods

- **Grid:** true prevalence 3% and 10% with 50,000 people, and 3% with 200,000; b = 1.0 and 1.5; SCAR, SAR and SAR2; 10 seeds each, 180 runs in all.
- **Fixed:** half of true cases recorded (c = 0.5); 100 predictors.
- **Each run:** a training set and a test set of the same size from the same population; methods are fitted on the training set.
- **Methods:** naive NTC; KM2 on the one-dimensional NTC score; modified LR (up to 1,000 iterations; converged in every run); PGlin; NTC-τMI, summarised both as mean score and as the share above 0.5. SAR-EM was not re-run; its figures come from the earlier 54 pilot runs.
- **20% scenario:** a separate earlier set-up with SAR recording only, 50 predictors, 50,000 people and 10 runs, comparing SAR-EM given all features with SAR-EM given the predictors that truly drive recording.

### Simulations of the new method

A second generator adds what the new method needs: a grouping feature with stable prevalence and a better-recorded holdout from the same population.

- **Population:** 40,000 training people and a holdout of 10,000; 50 predictors (one third normal, the rest binary), b = 1.5.
- **Recording rises with severity** in both sets: e = σ(a\_block + w z̃), where z̃ is the standardised true score βᵀx and w = 1. The intercept a\_block is set separately for each training group and for the holdout to hit its target share recorded.
- **Stable feature G:** training people are assigned at random to 5 groups, so true prevalence is the same in each, but recording differs: group k records c(1 + d uₖ) of its true cases, with uₖ evenly spaced from −1 to 1 and d = 0.4 (reduced if needed so the best group stays 2 points below the holdout). The groups average c.
- **Design:** 4 recording pairs (training / holdout: 40/60%, 60/75%, 70/85%, 80/90%) × 3 prevalences (2%, 5%, 10%) × 3 generators × 10 runs = 360 runs. The generators are (a) clean; (b) plus 3 predictors with no effect on true status; (c) as (b), but recording also depends on one of those predictors (weight 0.3, against 1.0 for severity), a recording driver unrelated to severity.
- **Method settings:** 18 candidate prevalences, log-spaced from 0.85 to 3.5 times the best group's recorded rate; up to 150 EM iterations per candidate; holdout filter on the top 5% with a floor of 0.9 (top 2% with a floor of 0.95 as a sensitivity check).
- **Pilot grid:** the new method was also added to the pilot grid above (same data and regimes, c = 0.5), with 5 groups, a holdout of 10,000 in which 90% of true cases are recorded, and a fixed grid of 20 evenly spaced candidates (1–10% at a true 3%, 3–30% at a true 10%).

## Pilot results: no method recovered prevalence

With half of true cases recorded, the established methods put a true prevalence of 3% at a median of 8.5% to 51%, and a true prevalence of 10% at 8.8% to 52%.

![Estimated prevalence by method, pooled over SCAR, SAR and SAR2](../figures/pilot_prevalence_pooled.png)

*3% and 10%: results/pilot\_rerun.csv, 180 runs (10 per setting), c = 0.5, 100 predictors, SCAR/SAR/SAR2 pooled, n = 50,000–200,000; SAR-EM from the earlier 54 pilot runs (not included in this repository). Pilot alternative PUL and holdout recorded rate: results/pilot\_newmethod\_fixedgrid.csv, the same 180 settings and seeds plus 5 groups and a 10,000-person holdout with 90% recorded; 20 evenly spaced candidates from 1–10% (truth 3%) or 3–30% (truth 10%); 34 runs with no passing candidate use the fallback anchor; not run at 20%. 20%: an earlier set-up (results not included in this repository), 10 runs, SAR only, 50 predictors, n = 50,000*

The same results split by recording scenario are in [the pilot study vignette](02_PUL-EHR_pilot_study.md) ([figure](../figures/pilot_prevalence_by_setting.png)).
SAR-EM came closest at 10%, but only when it was told which variables drive recording; under SCAR it still overestimated. At 20% (a separate, smaller set-up) SAR-EM was accurate only when given the variables that drive recording; with all features it estimated 28%, as PGlin did. Errors grow as prevalence falls, which is the range that matters for learning disability and autism, and do not shrink with sample size (results at 50,000 and 200,000 were the same). The failures are not artefacts of set-up: modified logistic regression converged in every run, and KM2 run on the one-dimensional classifier score, where it is best placed, still estimated 14% at a true 3%. NTC-τMI is designed to classify, not to estimate prevalence: whether its scores are averaged or the share above 0.5 is counted, it puts about half of everyone in the positive class. The pilot fixes recording at 50% of true cases; a full run across recording levels and 2–10% prevalence is planned.

The pilot alternative PUL method (next section) was run on the same 180 settings and seeds, with a 10,000-person holdout added in which 90% of true cases are recorded. Each run searched the same fixed grid of 20 evenly spaced candidate prevalences, 1–10% when the truth was 3% and 3–30% when it was 10%, so the search range does not depend on the recorded rates. Its median estimate was 2.9% at a true 3% (range 1.5–3.5%) and 8.7% at a true 10% (range 5.8–11.4%); 85% and 80% of runs were within 20% of the truth. Under SCAR the medians were 3.1% and 10.0%; under the two SAR regimes, 2.4% and 8.7%. In 34 of the 180 runs (20 at 3%, 14 at 10%), all under SAR, no candidate passed the holdout check and the fallback estimate was used; these fallbacks sat low (median 2.0% at a true 3%, 7.3% at 10%), so the fallback rule needs revisiting. Unlike an earlier run whose candidates were anchored on the best group's recorded rate, the estimates no longer simply track the holdout's recorded rate (correlation 0.25 at 3%, 0.07 at 10%). The existing methods' figures on the re-run data were within about one percentage point of those shown.

## Pilot alternative PUL method

We tested an alternative PU learning method in the spirit of SAR-EM, but with assumptions more closely tied to the clinical setting.

First, we assume a latent disease severity that is positively associated both with having the condition and with the probability of being recorded: more severe cases are more likely to be diagnosed, and less obvious cases are more likely to be missed. This pushes most undiagnosed cases into the lower-severity part of the population, where true prevalence is lower and there is less statistical power, which makes it harder for a PU method to recover true prevalence.

Second, we assume a categorical variable that splits the population into groups with roughly the same true prevalence. Depending on the context and the condition, this could be area, age group, sex, the size of the practice a person is registered with, or another variable. Recording may differ between the groups; true prevalence does not:

$$
\Pr(y = 1 \mid g) = \pi \quad \text{for every group } g
$$

This helps the model split the observed recorded rate into true prevalence and the probability of being diagnosed. While fitting the classifier, each group's intercept α\_g is set so that the group's mean predicted risk equals the same π.

Third, instead of supplying a single value of π, we specify a range in which population prevalence is expected to lie and treat every value in it as equally plausible (a uniform prior). For each candidate π on a grid across this range we fit the model under the constraint

$$
\frac{1}{n_g} \sum_{i \in g} \sigma(\alpha_g + \beta^\top x_i) = \pi \quad \text{for every group } g
$$

and keep only the better-fitting candidates: those whose log-likelihood is within 1.92 of the best (a 95% likelihood interval, roughly two standard errors).

In simulations this still left a wide range of plausible prevalences. We therefore add a final assumption about a better-recorded validation set, which can be a separately held-out part of the same data used only at this last step: among the 5% of its people with the highest predicted severity (from the models fitted on the training set), at least 90% of true cases are recorded. This mainly removes candidates from the top of the range.

In summary, the method rests on three assumptions:

1. **Latent severity.** Recording rises with how severe a case is, proxied by the model's own score z = βᵀx. The recording curve h is any increasing function (a spline made monotone by isotonic regression), not a fixed shape.
2. **Stable subgroups.** True prevalence is the same across the levels g of one chosen feature (for example birth cohort), while recording may differ across them.
3. **Better-recorded holdout.** In a researcher-chosen subset (for example high-quality practices) the most severe cases are almost all recorded. It can be a separately held-out part of the same data.

$$
f(x) = \sigma(\alpha_g + \beta^\top x), \quad \tfrac{1}{n_g}\textstyle\sum_{i \in g} f(x_i) = \pi \;\text{for every } g, \qquad e(x) = \sigma\{a_g + h(z)\},\; h \text{ increasing}
$$

For each candidate π on a grid we fit (β, α\_g, h, a\_g) by EM under the constraint and keep the profile log-likelihood ℓ(π). The candidates within the 95% likelihood set are the range the training data alone support:

$$
\mathcal{S}_{95} = \{\pi : \max_{\pi'} \ell(\pi') - \ell(\pi) \le 1.92\}
$$

### Fitting one candidate π

The recorded data have the likelihood below; the EM algorithm treats true status as missing for the unrecorded.

$$
\ell(\pi) = \sum_i \Big[ s_i \log\{e(x_i)\,f(x_i)\} + (1 - s_i) \log\{1 - e(x_i)\,f(x_i)\} \Big]
$$

1. **Start.** β from the naive logistic regression of s on x; e in each group set to its recorded rate divided by π.
2. **E-step.** Each person gets a soft label, the probability of being a true case given what is recorded. Recorded people are cases.

$$
w_i = \Pr(y_i = 1 \mid x_i, s_i) = \begin{cases} 1 & s_i = 1 \\[2pt] \dfrac{f(x_i)\{1 - e(x_i)\}}{1 - e(x_i) f(x_i)} & s_i = 0 \end{cases}
$$

3. **Outcome step.** A weighted logistic regression (L2 penalty) in which every person counts as a case with weight wᵢ, and every unrecorded person also as a non-case with weight 1 − wᵢ, gives β. The group intercepts are then re-solved so that every group's mean risk equals π.

$$
\hat\beta = \arg\max_\beta \sum_i w_i \log \sigma(\alpha_{g_i} + \beta^\top x_i) + \sum_{i: s_i = 0} (1 - w_i) \log\{1 - \sigma(\alpha_{g_i} + \beta^\top x_i)\}, \qquad \frac{1}{n_g}\sum_{i \in g} \sigma(\alpha_g + \hat\beta^\top x_i) = \pi
$$

4. **Recording step.** Among likely cases (weights wᵢ), s is regressed on a cubic B-spline of the standardised severity z = βᵀx (5 knots at quantiles) and group indicators. The spline part is projected onto an increasing curve by weighted isotonic regression (pool-adjacent-violators), and each a\_g is re-solved so the group's expected recorded count matches the observed one.

$$
h = \mathrm{PAVA}\{\textstyle\sum_k \theta_k B_k(z)\}, \qquad \sum_{i \in g} w_i\, \sigma\{a_g + h(z_i)\} = \sum_{i \in g} w_i\, s_i
$$

5. **Repeat** steps 2–4 until the mean log-likelihood changes by less than the tolerance (or 150 iterations in the simulations).

Because e cannot exceed 1, π cannot be smaller than the best-recorded group's rate, so the data give a firm lower end; above it the likelihood is often nearly flat, which is why the holdout is needed. By default the grid has 14 values, log-spaced from 0.8 to 6 times the highest group recorded rate (capped at 50%).

Each candidate fit is then scored on the holdout. Among the q = 5% of holdout patients with the highest predicted severity, recorded cases divided by predicted cases must reach at least 0.9; fits that predict too many or too few severe cases there are dropped.

$$
\frac{\sum_{i \in \text{top } q} s_i}{\sum_{i \in \text{top } q} \hat f_\pi(x_i)} \;\ge\; 0.9
$$

### Holdout filter and final estimate

The group intercepts do not carry over to a new dataset, so for each candidate the holdout intercept α\_h is set so that the holdout's mean predicted risk equals π. With q = 5%, let T be the holdout people in the top q of predicted risk, r\_T their recorded rate with standard error SE\_T, and p̄\_T their mean predicted risk; r and p̄ are the same over the whole holdout. Every grid candidate (not only those in the 95% set) is tested, allowing two standard errors of sampling noise:

$$
\underbrace{r_T + 2\,\mathrm{SE}_T \ge 0.9\, \bar p_T}_{\text{not too many severe cases predicted}} \qquad \underbrace{r_T - 2\,\mathrm{SE}_T \le \bar p_T, \quad r - 2\,\mathrm{SE} \le \bar p}_{\text{not fewer cases than are recorded}}
$$

The estimate is the geometric midpoint of the passing candidates, reported with their range. If none pass, the anchor is the candidate whose top-band ratio r\_T / p̄\_T is closest to 0.95, the middle of the band \[0.9, 1\].

$$
\hat\pi = \sqrt{\pi_{\min}^{\text{pass}}\; \pi_{\max}^{\text{pass}}}
$$

Setting α\_h from π means the holdout is assumed to share the training population's true prevalence. A holdout with a different case mix would need its own intercept, for example from the training fit's covariate effects alone; this is not yet tested.

First simulation results (360 runs: true π of 2%, 5% and 10%; four recording levels; three data generators; 10 runs per setting) show how the range of plausible π narrows at each step. Each range is the median lower and upper bound across the 30 runs of a setting, and the validation step is applied to the candidates left after the likelihood step; the last column counts runs whose final range contains the truth, allowing one grid step.

| Recording, training / holdout (severe cases recorded in holdout) | True π | Range searched | After likelihood step | After validation step | Truth inside final range |
| --- | --- | --- | --- | --- | --- |
| 80% / 90% (97%) | 2% | 1.5–6.3% | 1.7–6.0% | 1.7–2.4% | 100% of runs |
| 80% / 90% (97%) | 5% | 3.8–15.6% | 4.3–6.4% | 4.5–5.3% | 97% |
| 80% / 90% (97%) | 10% | 7.5–30.8% | 8.9–10.4% | 8.9–9.9% | 87% |
| 70% / 85% (95%) | 2% | 1.4–5.9% | 1.7–5.1% | 1.7–2.1% | 87% |
| 70% / 85% (95%) | 5% | 3.5–14.3% | 4.0–5.6% | 4.1–5.1% | 87% |
| 70% / 85% (95%) | 10% | 7.0–28.8% | 8.3–10.1% | 8.4–9.7% | 70% |
| 60% / 75% (90%) | 2% | 1.3–5.2% | 1.4–4.7% | 1.4–1.9% | 53% |
| 60% / 75% (90%) | 5% | 3.1–12.6% | 3.5–5.7% | 3.7–4.6% | 47% |
| 60% / 75% (90%) | 10% | 6.2–25.3% | 7.4–9.9% | 7.4–8.7% | 17% |
| 40% / 60% (80%) | 2% | 1.0–4.0% | 1.2–3.7% | 1.2–1.9% | 60% |
| 40% / 60% (80%) | 5% | 2.4–9.8% | 2.7–5.1% | 2.8–3.6% | 0% |
| 40% / 60% (80%) | 10% | 4.8–19.6% | 5.6–14.0% | 5.9–6.9% | 0% |

The search range spans about four times the best group's recorded rate. The likelihood step narrows it at 5% and 10%, but at 2% its upper end usually stays near the top of the grid, so on its own it gives little upper bound. The validation step then cuts the top of the range. Where the holdout records at least about 95% of its most severe cases (top six rows), the final range is narrow and contains the truth in 70–100% of runs. Where it records fewer (bottom rows), the final range sits below the truth: the method inherits the holdout's shortfall.

## Beyond logistic regression

The framework does not depend on the outcome model being linear, so the logistic regression can be swapped for a flexible learner such as gradient boosting or a neural network:

$$
f(x) = \sigma\{\alpha_g + m_\theta(x)\}, \qquad z = m_\theta(x)
$$

The EM step only needs a learner that accepts case weights (the soft labels) and a fixed offset (the group intercept α\_g), which boosting libraries and neural networks both support. The learned score m\_θ(x) becomes the severity scale, so the recording curve h and the holdout filter stay as they are. This would capture interactions and non-linear effects across the many coded predictors in CPRD Aurum.

## Challenges

- **Calibration of flexible models.** Prevalence is the mean of f(x), so it is only as good as the calibration of the probabilities. Boosted trees and neural networks overfit to recorded cases unless they are cross-fitted and regularised.
- **Severity proxy.** The model's score stands in for clinical severity. If recording is driven by something the score misses, such as a visible syndrome or school referral, the monotone assumption weakens.
- **Holdout assumption is untestable from the data.** The method cannot detect when severe cases are under-recorded in the holdout; in simulation it then underestimates by 20–40%. Justifying the holdout needs external evidence, for example practice audits or linked education or social-care data.
- **Choice of the stable feature.** Prevalence must be truly stable across that feature. A real cohort trend in prevalence, rather than in recording, would bias the estimate.
- **Width of the plausible range.** Training alone leaves an upper bound 2–4 times the lower bound; the holdout narrows it, but small holdouts give few severe cases to test.
- **Computation.** Each candidate π needs its own EM fit; with flexible learners and millions of CPRD patients this needs warm starts and parallel fitting.
- **Sensitivity analysis.** We need a way to report how far the range moves when each assumption is relaxed, for example bounds on how incomplete the holdout's severe-case recording could be.
