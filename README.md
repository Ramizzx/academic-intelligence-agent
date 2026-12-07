# Academic Intelligence Agent

**Turning learner data into proactive academic decisions.**

Academic operations teams need to know which cohorts are slipping, which learners could benefit from support, and what evidence backs each recommendation. Academic Intelligence Agent is a local Streamlit application that brings those decisions into one workflow. It generates its own synthetic learning activity, trains a real dropout model, explains predictions with SHAP, and answers academic questions through a controlled analytical and policy copilot.

**Independent portfolio demonstration.** The 5,000 learners, 25 cohorts, six programs, policies, and experiments are fictional. Model metrics measure performance within the simulation. The interface uses the supplied Great Learning visual assets as a branding reference.

## Product demo

[Open the live demo on Vercel](https://academic-intelligence-agent.vercel.app/).

![Executive Overview showing live-computed synthetic academic KPIs and engagement trends](docs/screenshots/executive-overview.png)

<details>
<summary>See the cohort comparison, learner SHAP waterfall, and cited policy answer</summary>

![Side-by-side comparison of academic measures across two cohorts](docs/screenshots/cohort-comparison.png)

![Individual dropout-risk explanation with a SHAP waterfall](docs/screenshots/learner-explanation.png)

![Academic Copilot answering an overdue-assignment policy question with citations](docs/screenshots/academic-copilot.png)

</details>

1. Open **Executive Overview** to inspect program health, matured outcomes, and the **Attendance watch**.
2. Select **AI Engineering Cohort E** in the watch panel and open its two-week investigation. Use **Compare two cohorts** in Cohort Analytics to inspect scoped KPI gaps and export the comparison.
3. In **Learner Intelligence**, save a high-risk profile to your session watchlist, export the filtered queue, and follow the profile link to its SHAP waterfall. In **AI Copilot**, ask “What is our policy for learners with overdue assignments?” to see a cited fictional policy.
4. Generate a **Weekly cohort performance** briefing and download the evidence in Markdown, HTML, or CSV.

The [interview walkthrough](docs/INTERVIEW_WALKTHROUGH.md) includes a spoken introduction, a timed demo, and 20 technical Q&As.

## Run locally

Install **Python 3.12** and clone the repository. The first build creates the local DuckDB database and model files in `artifacts/`. The dashboard, models, copilot, and policy lookup work offline once dependencies are installed.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS and Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/bootstrap.py
.venv/bin/python -m streamlit run app.py
```

Open [the local Streamlit application](http://localhost:8501). Rebuild the generated assets with `python scripts/bootstrap.py --force` using the environment's Python. With a local API key, copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Optional settings are `OPENAI_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_EMBEDDING_MODEL`. The chat narrator receives verified synthetic findings. When provider embeddings are enabled, the fictional policy chunks and retrieval query also go to the configured provider.

## Architecture

```mermaid
flowchart LR
    G[Seeded EdTech generator] --> V[DuckDB validation and reconciliation]
    V --> R[(Typed raw and validated layers)]
    R --> S[Business-ready SQL views]
    S --> D[Streamlit analytics and investigations]
    S --> F[Point-in-time dropout features]
    F --> M[Chronological model evaluation]
    M --> X[Active predictions and SHAP]
    S --> A[Bounded LangGraph copilot]
    X --> A
    K[Fictional Markdown policies] --> C[Section embeddings in Chroma]
    C --> A
    S --> B[Stakeholder briefing exports]
    X --> B
```

Python, Pandas, NumPy, and DuckDB power the generator and data layer. Scikit-learn, XGBoost, and SHAP handle prediction and attribution. Streamlit and Plotly render the ten app pages. LangChain, LangGraph, Chroma, and Pydantic handle model responses, routing, retrieval, and evidence validation. Pytest and GitHub Actions verify the offline path.

### Data pipeline and SQL views

The seeded generator produces normalized enrollment, attendance, assignment, assessment, engagement, mentoring, feedback, and intervention records over approximately 12 months. The warehouse stages typed data and checks duplicates, required values, valid ranges, foreign keys, freshness against the demo clock, and source-to-target counts. Publication replaces the previous validated database only after the checks pass. The health page runs an isolated fault that introduces a duplicate and an impossible attendance record.

| Business view | Responsibility |
|---|---|
| `vw_learner_360` | Joins dated academic signals to learner and cohort context. |
| `vw_cohort_health` | Returns enrollment, attendance, coursework, and outcome counts by cohort. |
| `vw_weekly_engagement` | Aggregates observed learner-weeks, engagement hours, and participation. |
| `vw_assessment_performance` | Records the best score and pass status per assessed learner, unit, and week. |
| `vw_dropout_features` | Emits point-in-time inputs and separates matured labels from active scoring rows. |
| `vw_academic_kpis` | Centralizes underlying cohort-week event counts and denominators. |
| `vw_intervention_candidates` | Exposes current engagement and academic signals for triage. |

The view-based layer stores a single definition for each metric and avoids duplicating derived tables across pages. Querying a view does the underlying work at read time. A larger deployment could materialize high-traffic aggregates and point-in-time snapshots to trade additional storage and refresh complexity for predictable latency and historical reproducibility.

Attendance uses attended over scheduled sessions. Assignment completion uses submissions over due assignments. Assessment pass rates count a learner-assessment once and use their best attempt. Completion and dropout rates use matured cohorts whose planned end falls within the date window. Weekly retention tracks original enrollees who have yet to withdraw. Cohort investigations align equal-length windows, check reporting completeness, and compare common cohorts and attendance changes across learner segments. Co-movement supports follow-up investigation.

### Dropout prediction and explanations

The target is a recorded withdrawal over the next **56 days**. Historical features stop at the fourth weekly observation. Active features stop at the fixed demonstration snapshot on **November 30, 2026**. The pipeline excludes target, future status, and identity fields from model inputs and fits preprocessing on training cohorts. A chronological embargo removes cohorts whose label windows overlap the next split's prediction timestamps.

The comparison includes a Dummy Classifier, Logistic Regression, Random Forest, and XGBoost. Validation average precision selects the classifier, with lower Brier score as a tie-breaker. The first validation cohort fits a sigmoid calibration candidate and the later validation cohort checks the Brier improvement. The final test evaluates the locked selection. Risk bands default to 30% and 50%, with adjustable thresholds and a capacity-limited queue. Model Evaluation includes the confusion matrix, reliability curve, and precision/recall trade-offs.

The generated run trained on 1,400 learners, validated on 400, and tested on 400. The embargo excluded 1,600 historical learners. The test dropout prevalence was **21.5%**.

| Candidate before calibration | Validation PR-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|
| Dummy Classifier | 0.2550 | 0.5000 | 0.2150 | 0.1723 |
| **Logistic Regression** | **0.5845** | **0.7556** | **0.4516** | 0.1784 |
| Random Forest | 0.5576 | 0.7166 | 0.3927 | 0.1804 |
| XGBoost | 0.5567 | 0.7165 | 0.3884 | 0.1916 |

**Selected model.** Calibrated Logistic Regression scored **0.1465** test Brier, **79.0%** accuracy, **53.6%** precision, **17.4%** recall, and **0.2632** F1 at the 50% alert threshold, with 301 true negatives, 13 false positives, 71 false negatives, and 15 true positives. ROC-AUC and PR-AUC were unchanged by calibration. The default threshold prioritizes a smaller queue. The app shows what changes as the threshold or capacity moves.

The SHAP module explains the chosen estimator on its native scale and aggregates one-hot program contributions. The app shows mean absolute global importance, the contribution distribution, and a learner waterfall. If calibration is selected, the displayed probability includes calibration and the waterfall remains on the estimator's underlying scale. SHAP attributes a model decision to its inputs. Intervention guidance uses separate rules tied to academic signals.

### Copilot, policy retrieval, and experiments

The LangGraph workflow understands the question, chooses one allowlisted tool, executes it through read-only analytical interfaces or the policy index, validates evidence, writes the response, and attaches sources. Analytics use parameterized data access. The workflow has one tool call per question and offers no learner messaging or write tools.

The policy loader chunks Markdown by section and preserves document, section, and topic. Chroma ranks vectors and supports topic filtering. Offline retrieval uses a concept-weighted TF-IDF embedding with no external downloads. An OpenAI-compatible embedding model can be enabled for live retrieval. Low-scoring searches abstain. Reproduce the labeled section retrieval evaluation with `python -m src.ai.evaluation`.

On the 25-question offline evaluation, top-1 section accuracy was **95.2%**, Recall@3 was **100%**, and MRR@3 was **0.976** over 21 answerable questions. The retriever abstained on all four out-of-scope questions. The rubric and questions live with the evaluation code.

The simulated A/B study assigns learners individually with a 50% treatment probability. It reports completion rates, absolute and relative uplift, a 95% Wald interval, a two-proportion significance test, a chi-square sample-ratio mismatch check, and pre-trial engagement balance. The power calculator uses an equal-allocation normal approximation. The generated treatment effect is an assumption for the demo.

### Briefings and scheduling

Export daily health, weekly cohort performance, and high-risk learner reports for Academic Operations, Program Managers, Mentors, and Leadership. Daily reporting uses the latest weekly source observations. Report numbers come from the SQL views and scoring artifacts. The CLI writes timestamped Markdown, HTML, and CSV bundles plus a JSONL job log.

```bash
python -m src.reporting.scheduler --kind "Weekly cohort performance" --audience "Program Manager"
```

For cron, use the repository as the working directory and invoke the virtual environment's Python. For Windows Task Scheduler, set **Program** to the full `.venv\Scripts\python.exe` path, **Arguments** to `-m src.reporting.scheduler`, and **Start in** to the repository directory. By default, output appears under `artifacts/reports/`.

## Relevance to EdTech Academic Operations

| Operational responsibility | Demonstrated workflow |
|---|---|
| End-to-end analytics ownership | Follow a learner engagement signal from a source event to a cohort report and intervention review. |
| Root-cause analysis | Align comparison windows, check missing coverage, and isolate where an academic KPI moved. |
| Predictive modelling | Evaluate a dropout baseline and calibrated candidates on chronological, disjoint cohorts. |
| Automated pipelines | Rebuild a validated warehouse and learner-risk artifacts with one command. |
| Foundational data models | Reuse conformed program, cohort, enrollment, and learner views across consumers. |
| Data quality | Gate publication on schema, freshness, integrity, and reconciliation rules. |
| AI-powered intelligence | Combine controlled analytical tools, model explanations, and cited policy retrieval. |
| Scheduled stakeholder insights | Generate material KPI changes and capacity-aware actions in audience-specific report bundles. |

## Verification and hosting

After setup, use the virtual environment's Python for these commands.

```bash
python -m pip check
python -m pytest -q
python scripts/smoke_app.py
python -m src.ai.evaluation
```

The local verification passed **27 Pytest tests** and the **10-page Streamlit smoke check**. Browser verification exercised all ten pages, a cited policy response, a report download, and the overview at a mobile viewport. The scheduler generated the weekly Markdown, HTML, and CSV bundle.

For [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the repository's `main` branch, entry point `app.py`, and Python 3.12. The first app session builds the synthetic database and models if no artifacts exist. A cold start therefore takes longer than a normal rerun. Offline mode needs zero secrets. To enable a provider, add `OPENAI_API_KEY` and any optional provider settings as root-level Streamlit secrets. Generated files on Community Cloud are local to the runtime and may be rebuilt after a restart.

## Known limitations and future improvements

- Simulated outcomes and a fixed historical clock make the project reproducible. Operational use would require consented data, temporal and subgroup monitoring, prospective validation, and reviewed outreach policy.
- Active snapshots span course weeks four through nine and use four weeks of activity. Historical snapshots are taken at course week four. A production rollout would validate model performance separately by learner tenure.
- Copilot routing covers approved intent patterns and processes one scoped analytical request per turn. The compact fictional retrieval set measures regression behavior within this domain.
- KPI movement and SHAP values identify where to investigate. A randomized field study would be needed to measure an intervention's actual effect.
- The app is designed as a single-instance local demo. A shared deployment would add authentication, role-based access, resilient scheduling, and artifact versioning.

Released under the [MIT License](LICENSE).
