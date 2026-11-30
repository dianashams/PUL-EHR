# PUL-EHR pilot study: method, assumptions and simulation results

Diana Shamsutdinova, King's College London · last updated 30 November 2026

A PDF version is in this folder: [02_PUL-EHR_pilot_study.pdf](02_PUL-EHR_pilot_study.pdf). The background, and why existing positive–unlabelled (PU) methods fail at this task, is in [vignette 01](01_why_current_PU_methods_miss_prevalence.md).

This vignette sets out the pilot version of PUL-EHR: the quantities it estimates, its identifying assumptions A0–A3, the constrained EM algorithm, the simulation design and the results, split by recording scenario. It describes the code as run in the pilot (`ehr_pul_stable.py`, `holdout_validation.py`, `run_simulations.py`, `run_pilot_rerun.py` at the repository root). Where the pilot code differs from the planned method, this is noted.

## 1. Setting and estimands

For individuals $i = 1, \dots, n$ in an EHR population:

- $X_i$ summarises the record over a look-back window (demographics, symptoms and developmental codes, comorbidities, prescriptions, referrals, contact patterns);
- $Y_i \in \{0, 1\}$ is latent membership of the target population (in the primary analysis, true condition status);
- $S_i \in \{0, 1\}$ is a recorded diagnosis. The core framework assumes recorded positives are true cases, $P(S = 1 \mid Y = 0) = 0$ (relaxed in Aim 2, section 7);
- $G_i \in \{1, \dots, k\}$ is a grouping feature;
- $H$ is a researcher-defined subset, used only to check candidate fits.

The condition model and the recording model are

$$
f(x) = P(Y = 1 \mid X = x), \qquad e(x) = P(S = 1 \mid Y = 1, X = x).
$$

The estimands are overall and subgroup latent prevalence, and the undiagnosed proportion:

$$
\pi = \mathbb{E}[f(X)], \qquad \pi_A = \mathbb{E}[f(X) \mid X \in A], \qquad \pi_{\text{undiagnosed}} = \pi - P(S = 1).
$$

### Why the data alone do not identify π

With no false positives, the data identify only the product

$$
P(S = 1 \mid x) = e(x)\, f(x).
$$

For any $k \ge 1$ with $e(x)/k$ still a valid probability, the pair $\{k f(x),\, e(x)/k\}$ fits the recorded data exactly as well as $\{f(x), e(x)\}$, but implies a prevalence $k$ times larger. Every PU method therefore needs assumptions that fix the split between $f$ and $e$. Existing methods assume a constant recording probability (SCAR), recording driven by named variables (SAR), or a functional link between recording and $f$ (Gerych et al., 2022). PUL-EHR replaces these with assumptions A0–A3, chosen to be clinically interpretable.

## 2. Model

The condition model has a group intercept and a score $z = m(x)$. In the pilot $m$ is linear:

$$
f(x, g) = \sigma\{\alpha_g + m(x)\}, \qquad m(x) = \beta^\top x, \qquad z = m(x),
$$

and the recording model uses the same score:

$$
e(x, g) = \sigma\{a_g + h(z)\}, \qquad h \text{ non-decreasing},
$$

where $\sigma$ is the logistic function, $\alpha_g$ and $a_g$ are group intercepts and $h$ is an unknown recording curve.

## 3. Identifying assumptions

**A0. Plausible prevalence range.** The user gives a range $[\pi_{\min}, \pi_{\max}]$ before fitting. A0 does not identify $\pi$; it defines the grid of candidates $\pi^{(1)} < \dots < \pi^{(J)}$ over which the other assumptions are evaluated. The range should be broad, and the output flags when the estimate sits at either end of it.

*Pilot:* $J = 20$ evenly spaced candidates, from 1% to 10% when the truth was 3% (step 0.47 percentage points) and from 3% to 30% when it was 10% (step 1.42 points). The range was set the same way for every method and every run, without using the recorded data.

**A1. Recording increases with recognisability.** Among true cases, people with a higher condition score are at least as likely to be recorded:

$$
h(z_1) \le h(z_2) \quad \text{whenever } z_1 \le z_2.
$$

The score $z$ is an ordinal proxy for how recognisable a case is, not a measure of severity, impairment or access. $h$ has no fixed shape.

*Pilot:* $h$ is a cubic B-spline in standardised $z$ (5 knots at quantiles), projected onto a non-decreasing curve by weighted isotonic regression (pool-adjacent-violators).

**A2. Stable latent prevalence across a grouping.** For a prespecified grouping $G$, latent prevalence is the same in every group while recording may differ:

$$
P(Y = 1 \mid G = g) = \pi \quad \text{for all } g, \qquad \text{i.e.} \qquad \frac{1}{n_g} \sum_{i \in g} \sigma(\alpha_g + z_i) = \pi.
$$

Candidates for $G$ include adjacent birth cohorts or comparable practices, subject to epidemiological justification. Characteristics with plausible true differences in prevalence (sex, ethnicity) are not assumed equal.

*Pilot:* $k = 5$ groups assigned at random, recording 30%, 40%, 50%, 60% and 70% of true cases (50% on average).

**A3. High recording among the highest-scoring observations in H.** Within the subset $H$, among people in the top $q$ of the score distribution ($T_q$), at least a share $\kappa$ of latent cases is recorded:

$$
P(S = 1 \mid Y = 1, Z \in T_q, H) \ge \kappa.
$$

$H$ may be better-recording practices, people with linked specialist or secondary-care data, or an ordinary held-out sample. The fitted models are transferred to $H$ without refitting, so the check is out of sample. The data cannot verify $\kappa$: it comes from external evidence where available, and otherwise is a sensitivity parameter.

*Pilot:* $H$ is a holdout of 10,000 people from the same population, with 90% of true cases recorded; $q = 5\%$, $\kappa = 0.9$.

## 4. Estimation: constrained EM over the π grid

### Likelihood

The observed-data log-likelihood for a candidate $\pi$ is

$$
\ell(\pi) = \max_{\beta, \alpha, a, h} \sum_{i=1}^{n} \Big[ s_i \log\{e(x_i)\, f(x_i)\} + (1 - s_i) \log\{1 - e(x_i)\, f(x_i)\} \Big] \quad \text{subject to A1 and A2 at } \pi .
$$

It is maximised by EM, treating $Y$ as missing among the unrecorded.

### One candidate π

1. **Start.** $\beta$ from the naive logistic regression of $S$ on $X$; $e$ in each group set to its recorded rate divided by $\pi$.

2. **E-step.** Soft labels, the probability of being a true case given the record:

$$
w_i = P(Y_i = 1 \mid x_i, s_i) =
\begin{cases}
1, & s_i = 1, \\
\dfrac{f(x_i)\{1 - e(x_i)\}}{1 - e(x_i)\, f(x_i)}, & s_i = 0.
\end{cases}
$$

3. **Condition step (A2).** A weighted, L2-penalised logistic regression in which every person counts as a case with weight $w_i$ and every unrecorded person also as a non-case with weight $1 - w_i$:

$$
\hat\beta = \arg\max_{\beta} \sum_{i} w_i \log \sigma(\alpha_{g_i} + \beta^\top x_i) + \sum_{i:\, s_i = 0} (1 - w_i) \log\{1 - \sigma(\alpha_{g_i} + \beta^\top x_i)\},
$$

then each $\alpha_g$ is re-solved by bisection so that $\frac{1}{n_g} \sum_{i \in g} \sigma(\alpha_g + \hat\beta^\top x_i) = \pi$.

4. **Recording step (A1).** Among likely cases (weights $w_i$), $S$ is regressed on the spline basis $B(z)$ and group indicators. The spline part is made monotone, and each $a_g$ re-solved so the group's expected recorded count matches the observed one:

$$
h = \mathrm{PAVA}\Big\{\textstyle\sum_{m} \theta_m B_m(z)\Big\}, \qquad \sum_{i \in g} w_i\, \sigma\{a_g + h(z_i)\} = \sum_{i \in g} w_i\, s_i .
$$

5. **Repeat** steps 2–4 until the mean log-likelihood changes by less than $10^{-9}$, or for at most 150 iterations.

### Profile likelihood set (A0–A2)

Repeating this for every candidate gives the profile log-likelihood $\ell(\pi^{(j)})$ and the 95% likelihood set

$$
\mathcal{S}_{95} = \Big\{ \pi^{(j)} : \max_{j'} \ell(\pi^{(j')}) - \ell(\pi^{(j)}) \le 1.92 \Big\}.
$$

Because $e \le 1$, no candidate below the best-recorded group's recorded rate fits, so the lower end is usually sharp. Above it the profile is often nearly flat, so A0–A2 alone leave a wide set.

### Holdout check (A3)

Group intercepts do not transfer to a new dataset, so for each candidate the holdout intercept $\alpha_H$ is set so that the holdout's mean predicted risk equals $\pi^{(j)}$ (the holdout is assumed to share the training population's prevalence). Let $\hat f_j$ be the predictions in $H$, $T_q$ the top $q$ of $H$ by $\hat f_j$, $r_T$ the recorded rate in $T_q$ with standard error $\mathrm{SE}_T$, and $\bar p_T$ the mean prediction there; $r$, $\mathrm{SE}$ and $\bar p$ are the same over all of $H$. Since recorded people are true cases, $r_T / \bar p_T$ estimates the completeness of recording in $T_q$ that candidate $j$ implies. A candidate passes if, allowing two standard errors,

$$
r_T + 2\,\mathrm{SE}_T \ge \kappa\, \bar p_T \qquad \text{and} \qquad r_T - 2\,\mathrm{SE}_T \le \bar p_T \qquad \text{and} \qquad r - 2\,\mathrm{SE} \le \bar p .
$$

The first condition is A3 (candidates that put too many cases among the highest scorers fail). The other two rule out candidates predicting fewer cases than are already recorded.

### Final estimate

The retained range is $[\pi^{\text{pass}}_{\min}, \pi^{\text{pass}}_{\max}]$ and the point estimate its geometric midpoint:

$$
\hat\pi = \sqrt{\pi^{\text{pass}}_{\min}\, \pi^{\text{pass}}_{\max}} .
$$

If no candidate passes, the pilot uses a fallback: the candidate whose $r_T / \bar p_T$ is closest to $(\kappa + 1)/2 = 0.95$.

**Pilot implementation notes.**

- The A3 check was applied to every grid candidate, not only to those in $\mathcal{S}_{95}$. The likelihood set was computed and is reported below, but the pilot estimate does not depend on it. The planned method applies A1–A3 in sequence and reports the range after each stage.
- The fallback has no theoretical basis; it was used to give every run a number and is reported separately.

## 5. Simulation design

### Data

Each run draws a population with known truth and gives each method $X$ and $S$ only.

- **Predictors:** $p = 100$, of which 10% normal, 10% log-normal, 10% uniform and 70% binary (prevalence of each drawn from 5–50%), all standardised.
- **True status:** $f(x) = \sigma(\alpha + \beta^\top x)$ with $\beta = b\, u / \lVert u \rVert$, $u \sim N(0, I_p)$, and $\alpha$ set so that mean risk equals $\pi$. Signal strength $b \in \{1.0, 1.5\}$ gives a true-model AUC of about 0.75 and 0.84.
- **Recording:** half of true cases are recorded, $\mathbb{E}[e(X) \mid Y = 1] = c = 0.5$, so recorded prevalence is 1.5% for a true 3% and 5% for a true 10%. Let $x_1$ be the first third of the predictors and $\gamma_j \sim N(0, 0.5^2)$.

| Scenario | Recording probability among true cases | In words |
| --- | --- | --- |
| SCAR | $e(x) = c$ | Every true case has the same chance of being recorded |
| SAR | $e(x) = \sigma(a + \gamma^\top x_1)$ | Recording depends on patient characteristics (a third of the predictors), not on how strongly they point to the condition |
| SAR2 | $e(x) = \sigma\{a + 0.75\, \mathrm{logit} f(x) + 0.25\, \gamma^\top x_1\}$ | Recording depends mostly on how strongly the characteristics point to the condition (a proxy for severity), and partly on the SAR characteristics |

SAR2 largely matches A1. SAR breaks it: recording is not tied to the condition score, so A3's highest scorers are not especially well recorded.

- **Groups (A2):** training people are assigned at random to 5 groups that share the true prevalence but record 30–70% of true cases (each group's recording intercept is set to hit its share). Under SCAR, recording within a group is constant.
- **Holdout (A3):** 10,000 further people from the same population, with the same recording mechanism and its intercept set so that 90% of true cases are recorded.

### Grid

- True prevalence 3% and 10% with $n = 50{,}000$ training people (plus a 50,000 test set), and 3% with $n = 200{,}000$.
- $b = 1.0$ and $1.5$; SCAR, SAR and SAR2; seeds 100–109.
- 180 runs in all: 40 per scenario at 3% and 20 at 10%.

### Comparators

Fitted on the same training data and seeds: the naive logistic regression on $S$ (recorded rate); KM2 on the classifier score; modified logistic regression; PGlin; NTC-τMI (share above 0.5). SAR-EM was not re-run; its figures come from 54 earlier pilot runs (12 per scenario at 3%, 6 at 10%). The comparators' formulas are in vignette 01.

## 6. Results

![Estimated prevalence by method and recording scenario](../figures/pilot_prevalence_by_setting.png)

*Dot: median across runs; line: range (minimum to maximum); dotted blue line: true prevalence; hollow dashed: recorded rate. Source: `results/pilot_rerun.csv` (comparators), `results/pilot_newmethod_fixedgrid.csv` (PUL-EHR); summary in [`results/pilot_summary_by_setting.csv`](../results/pilot_summary_by_setting.csv).*

PUL-EHR by scenario. Coverage counts a range as containing the truth if it does so to within one grid step; runs that fell back count as misses for the final range.

| True π | Scenario | Median estimate (IQR) | Within ±20% of truth | Fallback runs | Truth in likelihood set $\mathcal{S}_{95}$ | Truth in final range |
| --- | --- | --- | --- | --- | --- | --- |
| 3% | SCAR | 3.0% (2.9–3.3) | 100% | 0 / 40 | 100% | 95% |
| 3% | SAR | 2.4% (1.9–2.9) | 70% | 13 / 40 | 70% | 45% |
| 3% | SAR2 | 2.4% (2.4–2.9) | 85% | 7 / 40 | 58% | 48% |
| 10% | SCAR | 10.0% (9.4–10.7) | 100% | 0 / 20 | 100% | 100% |
| 10% | SAR | 8.7% (7.3–8.7) | 65% | 8 / 20 | 80% | 60% |
| 10% | SAR2 | 8.7% (8.3–8.9) | 75% | 6 / 20 | 80% | 70% |

Main findings:

- **The comparators overestimated, by a factor of about 1.6 to 17**, in every scenario. The exceptions are the naive recorded rate, which is half the truth by design, and SAR-EM, the closest comparator: it gave 6.6–11.5% for a true 3%, and at 10% fell below the truth under SAR and SAR2 (7.8% and 7.0%).
- **PUL-EHR was closest to the truth in every scenario.** Under SCAR it was unbiased. Under SAR and SAR2 the median was 13–19% below the truth.
- **Signal strength matters.** At 3%, 77% of runs were within ±20% with $b = 1.0$ and 93% with $b = 1.5$ (73% and 87% at 10%).
- **The training data alone leave a wide range.** Under SCAR the median likelihood set ran from 2.4% to 10% at a true 3% and from 8.7% to 22% at 10%; at 3% it reached the top of the A0 range in 65% of SCAR runs. A3 is what narrows it.
- **The SAR scenarios show the method's weak points.** Under SAR and SAR2 the final range was usually a single grid value, so it overstates precision, and in 34 of 120 runs no candidate passed the holdout check. The fallback estimates were low (median 2.0% at a true 3%, 7.3% at 10%).

### Interpretation

The low bias under SAR is consistent with A3 failing there. With $\kappa = 0.9$, A3 holds exactly under SCAR: the holdout records 90% of all true cases, including the highest scorers. Under SAR, recording does not rise with the condition score, so the holdout's highest scorers may be recorded at less than 90%. The method then reads the shortfall as fewer true cases and underestimates, as it did in earlier simulations with a holdout that under-recorded severe cases. SAR2 partly satisfies A1, and the fit is better than under SAR, but the 25% SAR component still pulls the estimate down.

## 7. Extension: limited over-ascertainment (Aim 2)

The core framework assumes recorded positives are true cases. Aim 2 relaxes this with a probability of recording among people outside the target population,

$$
\varepsilon(x) = P(S = 1 \mid Y = 0, X = x), \qquad P(S = 1 \mid x) = e(x)\, f(x) + \varepsilon(x)\{1 - f(x)\}.
$$

$\varepsilon(x)$ is not estimated from the same data. It is treated as a bounded sensitivity parameter, and the compatible prevalence region is reported across plausible bounds. The E-step generalises to

$$
w_i =
\begin{cases}
\dfrac{e(x_i) f(x_i)}{e(x_i) f(x_i) + \varepsilon(x_i)\{1 - f(x_i)\}}, & s_i = 1, \\[10pt]
\dfrac{\{1 - e(x_i)\} f(x_i)}{1 - e(x_i) f(x_i) - \varepsilon(x_i)\{1 - f(x_i)\}}, & s_i = 0.
\end{cases}
$$

Observed prevalence can be close to target prevalence even when under-recording and over-ascertainment coexist, which hides both. This extension is planned and was not part of the pilot.

## 8. Limitations of the pilot and next steps

- **The simulations favour the method.** A2 holds by construction (groups are random), and the holdout shares the training population's prevalence and recording mechanism. Real data will test both.
- **Range reporting.** The final range often collapses to one grid value under SAR. A finer grid, bootstrap intervals and reporting the range after each assumption (A0; A0–A1; A0–A2; A0–A3) are planned.
- **Fallback.** Runs with no passing candidate need a principled rule, or should be reported as "no estimate".
- **Sensitivity to $q$, $\kappa$ and the choice of $G$.** Only $q = 5\%$, $\kappa = 0.9$ was run in this grid.
- **Flexible learners.** Replacing $\beta^\top x$ with a gradient-boosting or neural-network score $m_\theta(x)$ needs only a learner that accepts case weights and a fixed offset; calibration and cross-fitting need care.
- **Scope.** One recording level ($c = 0.5$), two prevalences and linear models. Wider simulations and CPRD validation follow.

## References

- Bekker, J. & Davis, J. (2018). Estimating the class prior in positive and unlabeled data through decision tree induction. *AAAI*.
- Bekker, J., Robberechts, P. & Davis, J. (2019). Beyond the selected completely at random assumption for learning from positive and unlabeled data. *ECML PKDD*.
- Gerych, W., Hartvigsen, T., Buquicchio, L., Agu, E. & Rundensteiner, E. (2022). Recovering the propensity score from biased positive unlabeled data. *AAAI*.
- Elkan, C. & Noto, K. (2008). Learning classifiers from only positive and unlabeled data. *KDD*.
- Ramaswamy, H., Scott, C. & Tewari, A. (2016). Mixture proportion estimation via kernel embeddings of distributions. *ICML*.
- Jaskie, K., Elkan, C. & Spanias, A. (2019). A modified logistic regression for positive and unlabeled learning. *Asilomar*.
- Teisseyre, P. et al. (2025). NTC-τMI.
