# PUL-EHR: estimating under-recorded prevalence from electronic health records

PUL-EHR is a positive–unlabelled (PU) learning method for estimating the **latent prevalence** of conditions that are under-recorded in electronic health records (EHR), such as learning disability and autism in UK primary care. It is developed in the ENHANCED project (NIHR163394) at King's College London.

The method targets calibrated prevalence, overall and by subgroup, rather than classification. It replaces the usual recording assumptions of PU learning with clinically interpretable ones (A0–A3 below) and reports the range of prevalence those assumptions support.

**Status:** pilot. The method has been tested in simulation only; it has not yet been validated on real data. No patient data are included: all results come from simulated populations.

## Contents

| Path | What it is |
| --- | --- |
| [`vignettes/01_why_current_PU_methods_miss_prevalence.md`](vignettes/01_why_current_PU_methods_miss_prevalence.md) ([PDF](vignettes/01_why_current_PU_methods_miss_prevalence.pdf)) | Primer: why existing PU methods fail to recover prevalence, with the pilot comparison and first results of the new method |
| [`vignettes/02_PUL-EHR_pilot_study.md`](vignettes/02_PUL-EHR_pilot_study.md) ([PDF](vignettes/02_PUL-EHR_pilot_study.pdf)) | Pilot study: setting, assumptions, constrained EM algorithm, simulation design and results by recording scenario, with the maths |
| [`figures/conceptual_framework.png`](figures/conceptual_framework.png) | The two estimation questions (Q1 latent prevalence; Q2 population-need prevalence) |
| [`figures/pilot_prevalence_by_setting.png`](figures/pilot_prevalence_by_setting.png) | Pilot results by recording scenario (SCAR, SAR, SAR2) |
| [`figures/pilot_prevalence_pooled.png`](figures/pilot_prevalence_pooled.png) | Pilot results pooled over scenarios, including the 20% SAR set-up |
| [`results/pilot_summary_by_setting.csv`](results/pilot_summary_by_setting.csv) | Median and range of each method's estimate by true prevalence and scenario |

Code, at the repository root:

| File | What it does |
| --- | --- |
| `ehr_pul_stable.py` | The estimator, class `StableSeverityPUL`: constrained EM over the π grid (A0–A2) and the profile likelihood |
| `holdout_validation.py` | The A3 holdout check, `score_on_holdout` |
| `ehr_pul.py` | Shared helpers (E-step, intercept calibration) and the earlier fixed-prior version `EHRPUL` |
| `run_simulations.py` | Data generation (SCAR, SAR, SAR2; groups; holdout) and every method compared |
| `run_pilot_rerun.py` | The 180-run pilot grid |
| `run_holdout_simulations.py` | The earlier 360-run holdout study reported in vignette 01 |

Run-level results are in `results/`: `pilot_rerun.csv` (existing methods), `pilot_newmethod_fixedgrid.csv` (PUL-EHR with the fixed grid), `pilot_newmethod.csv` (an earlier PUL-EHR run with candidates tied to the recorded rate) and `holdout_sim_*.csv` (the holdout study). Install with `pip install -r requirements.txt`; the existing methods in `run_simulations.py` also need [PUBiasCalibration](https://github.com/TimoM99/PUBiasCalibration).

## The problem

![Conceptual framework: Q1 latent prevalence under incomplete recording; Q2 population-need prevalence under imperfect ascertainment](figures/conceptual_framework.png)

**Q1** (Aim 1): recorded diagnoses are a subset of true cases, so recorded prevalence understates latent prevalence. **Q2** (Aim 2): when diagnostic and population-need thresholds differ, some recorded diagnoses fall below the need threshold while some cases above it go unrecorded, so recorded prevalence can be close to the target while both problems are present.

## Theoretical setting

For individuals $i = 1, \dots, n$ in an EHR population:

- $X_i$ summarises the longitudinal record over a look-back window (demographics, symptoms and developmental codes, comorbidities, prescriptions, referrals, contact patterns);
- $Y_i$ indicates latent membership of the target population (1/0), defined in the primary analysis by underlying condition status. The core framework assumes that recorded positives belong to the target population; this is relaxed in Aim 2;
- $S_i$ indicates a recorded diagnosis (1/0); $G_i$ is a grouping feature ($1, \dots, k$);
- $H$ is a researcher-defined better-recorded subset.

The condition model and the recording model are

$$
f(x) = P(Y = 1 \mid X = x), \qquad e(x) = P(S = 1 \mid Y = 1, X = x).
$$

The primary estimands are overall and subgroup latent prevalence, and the undiagnosed proportion:

$$
\pi = \mathbb{E}[f(X)], \qquad \pi_A = \mathbb{E}[f(X) \mid X \in A], \qquad \text{undiagnosed proportion} = \pi - P(S = 1).
$$

Assuming recorded positives are true cases, the observed data identify only

$$
P(S = 1 \mid x) = e(x)\, f(x).
$$

Existing approaches impose assumptions on $e(x)$: SCAR, a constant recording probability (Bekker & Davis, 2018; Bekker et al., 2019); SAR, recording determined by specified propensity attributes (Bekker et al., 2019); and functional-link methods relating recording to disease probability (Gerych et al., 2022). These assumptions may not reflect clinical practice. Recognition and coding depend on disease severity and other clinical characteristics, which may overlap with predictors of the underlying condition, so the recording mechanism cannot necessarily be specified independently of the condition model. PUL-EHR develops clinically interpretable identifying assumptions aimed specifically at calibrated prevalence estimation.

## Identifying assumptions (Aim 1)

The method combines a plausible prevalence range (A0) with three clinically motivated restrictions (A1–A3). The compatible prevalence region is characterised, and the contribution of each restriction is evaluated through ablation and sensitivity analysis.

The models are

$$
f(x) = \sigma\{\alpha_g + m(x)\}, \qquad z = m(x), \qquad e(x) = \sigma\{a_g + h(z)\},
$$

where $\sigma$ is the logistic function, $\alpha_g$ and $a_g$ are group-specific intercepts, $m$ is a risk score and $h$ is an unknown recording curve.

**A0. Plausible prevalence range.** Before fitting, the user specifies a scientifically plausible range $[\pi_{\min}, \pi_{\max}]$ for latent prevalence, informed by existing epidemiology, previous surveys, recorded prevalence and clinical judgement. A0 does not identify prevalence by itself; it defines the transparent search space over which the likelihood and the other assumptions are evaluated. The default workflow encourages a deliberately broad range and flags if the final estimate is truncated by either boundary. Narrowing relative to A0, and scenarios where the supplied range excludes the truth, will be examined.

**A1. Recording increases with disease burden or diagnostic recognisability.** A parsimonious condition-model score is used as an ordinal proxy for recognisability among true cases. This is a modelling restriction, not a measure of severity, functional impairment or access. $h$ is constrained only to be non-decreasing,

$$
h(z_1) \le h(z_2) \quad \text{whenever } z_1 \le z_2,
$$

and is estimated as a monotone spline. Departures from monotonicity, and if justified a distinct clinically prespecified recognisability score, will be examined.

**A2. Stable latent prevalence across selected groups.** A1 alone is unlikely to be enough for identification: it implies that most of the obvious cases are already recorded, and that the missing cases are more likely among people who look less like the recorded ones. A2 adds that, where clinically justified, a prespecified grouping $G$ has similar latent prevalence despite different recording probabilities. Exact equality is the starting restriction:

$$
P(Y = 1 \mid G = g) = \pi \quad \text{for all } g, \qquad \text{i.e.} \qquad \frac{1}{n_g} \sum_{i \in g} \sigma(\alpha_g + z_i) = \pi .
$$

Adjacent cohorts, birth cohorts or comparable practices may be candidates, subject to epidemiological justification and population composition. Sex, ethnicity and other characteristics with plausible true prevalence differences will not be assumed equal.

**A3. Minimum recording coverage among high-scoring observations.** Within at least one prespecified subset $H$, latent cases with the strongest evidence for the condition are highly likely to be recorded. Within a user-defined top quantile $T_q$ of the holdout score distribution, at least a proportion $\kappa$ of latent cases is assumed to have a recorded diagnosis:

$$
P(S = 1 \mid Y = 1, Z \in T_q, H) \ge \kappa .
$$

$H$ may be records from better-recording practices or a specific area, people with linked specialist or secondary-care information, another independently better-ascertained subset, or an ordinary held-out sample not used to fit the condition and recording models. An ordinary holdout is not assumed to be better recorded overall: the fitted models and score are transferred without refitting, and the restriction is evaluated only among unseen highest-scoring observations. The lower bound $\kappa$ supplies the additional identifying information, and sample splitting makes the restriction out of sample, which controls circularity and overfitting but cannot verify $\kappa$. An independently better-recorded subset, where available, may replace or supplement the ordinary holdout and justify a larger $\kappa$. Otherwise $\kappa$ and $q$ are sensitivity parameters with no universal default; the package reports sensitivity across plausible combinations and warns when conclusions are sensitive or the prevalence interval stays wide.

In summary:

- **A1.** Recording increases with diagnostic recognisability.
- **A2.** Latent prevalence is stable across a prespecified grouping.
- **A3.** Coverage is high among the highest-scoring observations.

Under A0–A3 prevalence may be partially identified; point identification is not assumed. Whether the compatible set is informative, and whether its numerical approximation captures all feasible values, is part of the work.

## Estimation

The pilot solves the model with a likelihood-based constrained EM algorithm. For each candidate $\pi$ on a grid over the A0 range, the EM alternates between soft latent labels and constrained updates of the condition model (A2) and the recording model (A1). The profile likelihood over $\pi$, filtered by A3, gives the retained range and a central estimate. The algorithm is given in full in [vignette 02](vignettes/02_PUL-EHR_pilot_study.md) (section 4).

The package will show the compatible prevalence range after each stage (A0–A1; A0–A2; A0–A3), so users can see which assumptions contribute identification and how strongly the estimate depends on each.

Planned work:

- Formalise and stabilise the estimator: convergence, warm starts across the $\pi$ grid, profile-likelihood intervals and bootstrap uncertainty.
- Add subgroup estimates and calibration diagnostics.
- Make $\kappa$, $q$ and the choice of $G$ explicit sensitivity parameters, report how far $\pi$ moves as each is relaxed, and flag weak identification (a flat profile likelihood, few holdout candidates).
- Explore flexible models for $f(x)$ and $e(x)$, including LightGBM and neural networks, with cross-fitting. Predictive flexibility alone cannot resolve non-identifiability, so the main contribution is the identifying restrictions, their separate and joint contributions, and sensitivity to their violation. Flexible learners are retained where they improve prevalence recovery and calibration.

## Extension to limited over-ascertainment (Aim 2)

The core framework assumes recorded positives belong to the target population. Aim 2 relaxes this by allowing a limited probability of recording among people outside it, to cover overdiagnosis, coding inaccuracies, or differences between diagnostic and population-need thresholds (Q2 in the figure):

$$
\varepsilon(x) = P(S = 1 \mid Y = 0, X = x), \qquad P(S = 1 \mid X = x) = e(x)\, f(x) + \varepsilon(x)\{1 - f(x)\}.
$$

$\varepsilon(x)$ is not identified from the same data. It is treated as a bounded sensitivity parameter, and the effect of plausible bounds on the compatible prevalence region and its uncertainty is evaluated. Observed prevalence may be close to target prevalence even when under-recording and over-ascertainment coexist, masking both.

## Pilot evidence

We ran simulations with a known true prevalence of 3% and 10%, 100 predictors and 50,000–200,000 observations. Half of true cases were recorded, so the data showed a diagnosed prevalence of 1.5% and 5%. Recording was simulated three ways:

- **SCAR:** completely at random;
- **SAR:** depending on patient characteristics;
- **SAR2:** depending mainly on how strongly those characteristics indicate the condition, mimicking more severe cases being more likely diagnosed. SAR2 largely matches A1.

PUL-EHR used a grid of 20 evenly spaced candidates (1–10% for a true 3%, 3–30% for 10%), five groups with stable prevalence and recording of 30–70% of true cases, and a holdout of 10,000 people in which 90% of true cases are recorded ($q = 5\%$, $\kappa = 0.9$). Existing methods were fitted to the same data.

![Pilot results by recording scenario](figures/pilot_prevalence_by_setting.png)

| True π | Scenario | PUL-EHR median (IQR) | Within ±20% of truth | Closest existing method (median) |
| --- | --- | --- | --- | --- |
| 3% | SCAR | 3.0% (2.9–3.3) | 100% | PGlin 10.9% |
| 3% | SAR | 2.4% (1.9–2.9) | 70% | SAR-EM 8.1% |
| 3% | SAR2 | 2.4% (2.4–2.9) | 85% | SAR-EM 6.6% |
| 10% | SCAR | 10.0% (9.4–10.7) | 100% | SAR-EM 11.4% |
| 10% | SAR | 8.7% (7.3–8.7) | 65% | SAR-EM 7.8% |
| 10% | SAR2 | 8.7% (8.3–8.9) | 75% | SAR-EM 7.0% |

Existing methods overestimated prevalence, by a factor of up to 17, in every scenario, except SAR-EM at 10% under SAR and SAR2. PUL-EHR was closest to the truth in every scenario: unbiased under SCAR, and 13–19% low under SAR and SAR2. In 34 of the 120 SAR and SAR2 runs no candidate passed the holdout check and a fallback estimate was used.

These results are promising, but the simulations favour the method (the groups are random, so A2 holds by construction, and the holdout comes from the same population). Wider simulations and real-data validation are needed. Details, coverage of the retained ranges and limitations are in [vignette 02](vignettes/02_PUL-EHR_pilot_study.md) (sections 6 and 8).

## Quick start

```python
import numpy as np
from ehr_pul_stable import StableSeverityPUL
from holdout_validation import score_on_holdout

grid = np.linspace(0.01, 0.10, 20)                       # A0: plausible range
m = StableSeverityPUL(pi_grid=grid).fit(X_train, s_train, groups=G_train)   # A1, A2
m.profile_                                               # profile likelihood per candidate pi

sc = score_on_holdout(m, X_holdout, s_holdout,           # A3: top 5%, kappa = 0.9
                      completeness_floor=None, top_share=0.05, top_floor=0.90)
passing = sc.loc[sc["passes"], "pi"]
pi_hat = np.sqrt(passing.min() * passing.max())          # geometric midpoint
```

To reproduce the pilot grid (about 5–6 hours on 2 cores; rerunning resumes where it stopped):

```bash
python run_pilot_rerun.py --stable --fixed-grid --out results/pilot_newmethod_fixedgrid.csv --jobs 2
```

## How to cite

Use GitHub's **Cite this repository** button (top right of the repository page), which reads [`CITATION.cff`](CITATION.cff). To cite a vignette:

> Shamsutdinova, D. (2026). *PUL-EHR pilot study: method, assumptions and simulation results* (Vignette 02, version 0.1.0). PUL-EHR. https://github.com/dianashams/PUL-EHR/blob/main/vignettes/02_PUL-EHR_pilot_study.pdf

> Shamsutdinova, D. (2026). *Why current PU methods miss prevalence* (Vignette 01, version 0.1.0). PUL-EHR. https://github.com/dianashams/PUL-EHR/blob/main/vignettes/01_why_current_PU_methods_miss_prevalence.pdf

```bibtex
@misc{shamsutdinova2026pulehr,
  author       = {Shamsutdinova, Diana},
  title        = {{PUL-EHR} pilot study: method, assumptions and simulation results},
  howpublished = {Vignette 02, version 0.1.0, \url{https://github.com/dianashams/PUL-EHR}},
  year         = {2026},
  note         = {Accessed 30 November 2026}
}
```

## References

- Bekker, J. & Davis, J. (2018). Estimating the class prior in positive and unlabeled data through decision tree induction. *AAAI*.
- Bekker, J., Robberechts, P. & Davis, J. (2019). Beyond the selected completely at random assumption for learning from positive and unlabeled data. *ECML PKDD*.
- Gerych, W., Hartvigsen, T., Buquicchio, L., Agu, E. & Rundensteiner, E. (2022). Recovering the propensity score from biased positive unlabeled data. *AAAI*.

Further references, and the methods compared in the pilot, are in the vignettes.
