# Academic Intelligence Agent interview walkthrough

## 30-second introduction

Academic operations teams need to decide which cohorts and learners to support each week. I built an end-to-end simulator that takes learner activity from relational events through validation, DuckDB analytics and a dropout model. An operations manager can see a cohort decline, inspect the underlying data, review a learner’s risk with SHAP and check the relevant policy in a cited copilot response. The application also packages the evidence into role-specific briefings. The demo uses synthetic records and runs locally without API credentials.

## Three-minute product demonstration

Run `python scripts/bootstrap.py` and `streamlit run app.py` before the interview. Keep the app on **Executive Overview** and use the default date range for the opening view. The reference date is 30 November 2026 on the synthetic calendar.

| Time | Screen | What to show |
| --- | --- | --- |
| 0:00–0:30 | Executive Overview | Explain the weekly decision workflow. Show the cohort and program filters, observed completion and dropout, and the separately scored high-risk learners. Read the displayed denominators. |
| 0:30–1:10 | Cohort Analytics | Select **AI Engineering Cohort E (C25)** and compare two-week attendance windows through 30 November. Point to the valid denominator in each period, the affected learner segments and the associated engagement or assignment change. Say what you would verify before changing the delivery schedule. |
| 1:10–1:55 | Learner Intelligence and Explainable AI | Open the highest-ranked active learner, **L04898** with the default seed. Read the eight-week probability and the intervention rule. Open **Explainable AI**, show which signals raise or lower the score, and identify the SHAP output units. |
| 1:55–2:30 | AI Copilot | Ask “What is our policy for learners with overdue assignments?” Open the cited document section and explain that the offline answer came from the fictional policy library. |
| 2:30–3:00 | Automated Briefings and Model Evaluation | Generate the weekly Program Manager briefing and point to the download. End on the chosen model’s test PR-AUC, positive-class prevalence and Brier score, using the values shown in the app. |

## Architecture explanation

1. **Synthetic event source.** A seeded generator creates 5,000 learners, 25 cohorts, six programs and a year of dated activity. Separate fact tables capture sessions, assignments, engagement, assessments and interventions.
2. **Warehouse and quality gate.** The build checks the input schema, key uniqueness, ranges, references, freshness and row reconciliation. It publishes a validated DuckDB snapshot. SQL views define the grains, denominators and point-in-time features consumed by the application.
3. **Dropout model and explanations.** Training fits a preprocessing transformer and compares the prior baseline, Logistic Regression, Random Forest and XGBoost. Validation selects the estimator and tests whether sigmoid calibration improves Brier score. Held-out cohorts supply the final evaluation. The current learner queue uses the persisted scorer and explanation functions.
4. **Assistant and delivery.** LangGraph routes each question to one approved tool and validates results before producing a cited answer. Chroma stores fictional policy sections with title and section metadata. Briefings use the same validated metrics and save Markdown, HTML and CSV files through a standalone scheduler entry point.

## Five technical decisions

1. **Keep KPI definitions in SQL.** Shared views and the parameterized scorecard preserve consistent event grains and denominators across Streamlit, the copilot and reports. Use query profiles to decide which expensive views to materialize at larger volumes.
2. **Simulate label availability.** Chronological splits keep whole cohorts together and omit boundary cohorts whose outcomes could still be unresolved when the next period starts. This costs training rows and makes the holdout closer to a real release decision.
3. **Separate ranking, calibration and operations policy.** Validation average precision selects the ranker. Brier score assesses a calibration candidate. A probability cutoff and a top-of-queue capacity each answer different operational questions.
4. **Route the assistant through a small tool registry.** Parameterized read-only queries, approved intent routes, result validation and a one-call budget bound the assistant’s access. Optional generation receives retrieved findings and can fall back to a deterministic answer.
5. **Exercise the full local workflow.** The reproducible data, model artifacts, cited retrieval and downloadable reports support a complete product demo without cloud setup. The same artifacts also give tests a defined contract.

## Twenty likely interview questions

1. **What decision does the project improve?** It helps an academic operations manager choose which cohort change to investigate and which learners to review with the available mentor capacity.
2. **How do you define dropout?** A recorded withdrawal after the historical week-four snapshot and within 56 days. Active learners have unseen outcomes and receive forward-looking probabilities.
3. **Why generate relational data?** Separate event grains let the project demonstrate join keys, assessment retakes, late or missing events, and reliable denominators across several academic processes.
4. **Where does the label signal come from?** A noisy probabilistic generator uses factors such as preparation, latent engagement and early activity. Random dropout draws leave error even when the model sees strong observed signals.
5. **How do you keep outcome leakage out of the feature matrix?** SQL windows stop at the dated snapshot. Python uses an explicit input allowlist. Outcome, identity and horizon fields stay outside preprocessing.
6. **What would a random row split miss?** A random split would blur calendar shifts and put learners from the same cohort on both sides. Whole-cohort splits with 56-day label gaps reflect the decision calendar.
7. **Why use a prior-based baseline?** Predicting the training dropout prevalence gives a simple probability benchmark. Its average precision on each holdout equals that holdout’s positive-class prevalence.
8. **How did you handle class imbalance?** The three candidate classifiers use balanced weights, balanced subsample weights or a training-set positive weight ratio. The calibration check then measures the probability impact of weighted training.
9. **How is the winner chosen?** The candidate with the highest validation average precision wins, with Brier score as a tie-breaker. Final test scores are computed after this selection.
10. **When do you calibrate probabilities?** A sigmoid fit on the earlier validation cohort is evaluated on the later validation cohort. It must improve Brier score by at least 0.002 to be used in active scoring.
11. **How would an operations manager set thresholds?** Review held-out precision, recall and false alerts under a proposed cutoff, then apply the team’s capacity to the highest-priority alerts. Revisit the rule when prevalence or costs change.
12. **What does a SHAP contribution mean here?** It is the additive contribution of a feature to the base estimator’s score. The reported unit is raw log-odds or uncalibrated probability, depending on the estimator. Establishing causal effects requires separate evidence.
13. **How are historical completion and dropout rates computed?** Outcomes enter the numerator only for cohorts that mature by the selected end date. Their denominator is the corresponding matured learner population.
14. **How is a cohort decline investigated?** The analysis compares the same KPI over two equal-length periods, checks coverage, breaks out affected segments and reports supporting changes in associated metrics.
15. **How do you stop the copilot from changing data?** A finite graph invokes one registered tool. Analytics use predefined parameterized queries over a read-only connection. Recommendations enter the interface as review items.
16. **How do you evaluate policy retrieval?** A labelled question set checks whether the intended document section is retrieved. Hit rate and reciprocal rank track relevance, and out-of-scope questions check whether the system can abstain.
17. **What happens when the language model is unavailable?** The SQL and scoring paths keep running. Chroma can use local concept-normalized TF-IDF vectors and replies use deterministic tool output and policy excerpts.
18. **How do you distinguish predictions from intervention results?** Dropout probability ranks need for review. An independently randomized simulation demonstrates a treatment/control effect estimate, its uncertainty and checks on the randomization.
19. **What happens when the pipeline sees invalid data?** The quality gate reports failures and leaves the last successful snapshot in place. The isolated fault demo shows the gate finding a duplicate and an invalid attendance record.
20. **What is the first step before production use?** Agree on a real withdrawal label and intervention policy, then validate the features and thresholds on de-identified longitudinal data. Review calibration and error rates across relevant learner groups with academic and privacy stakeholders.

## Known limitations and future improvements

- The source is synthetic and the demo clock is fixed. Reported metrics describe the generated population and the held-out cohorts in this repository. Real institutional outcomes require outcome audits and external validation.
- Historical learners are scored at week four. Active learners are scored on four trailing weeks at the demo date and can be further along in their courses. Backtest rolling, age-aligned snapshots and monitor distribution shift before operations use.
- The small fictional policy library and bounded intent routes are designed around common academic questions. Expand section-labelled questions and track low-evidence cases before expanding the available tools.
- The randomized experiment uses simulated intervention outcomes. A real pilot needs a defined objective, follow-up window, randomization scheme and staff-approved contact rules.
- This is a single-machine deployment with local artifacts. A larger rollout would need role-based access, reviewed data retention, auditable intervention outcomes, alert monitoring and managed scheduled execution.
