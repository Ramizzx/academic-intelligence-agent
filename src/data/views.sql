-- Weekly event keys label snapshots closed on the listed Monday. The synthetic
-- demo clock is independent of the host date and prevents future activity reads.
CREATE MACRO main.metric_ratio(numerator, denominator) AS (numerator::DOUBLE / nullif(denominator, 0));

CREATE VIEW main.vw_enrollment_dimension AS
SELECT e.learner_id, l.learner_name, e.cohort_id, c.cohort_name,
    p.program_id, p.program_name, e.enrollment_date, c.planned_end_date,
    e.target_status, e.outcome_date
FROM validated.enrollments e
JOIN validated.learners l USING (learner_id)
JOIN validated.cohorts c USING (cohort_id)
JOIN validated.programs p USING (program_id);

-- One assessment unit per learner and week. Retakes may improve the pass result
-- but never create an additional unit in the pass-rate denominator.
CREATE VIEW main.vw_assessment_performance AS
WITH best_attempt AS (
    SELECT learner_id, week_start, assessment_name, max(score) AS best_score, count(*) AS attempts
    FROM validated.assessment_attempts
    GROUP BY learner_id, week_start, assessment_name
)
SELECT a.*, e.cohort_id, e.cohort_name, e.program_name,
    (a.best_score >= 60)::INTEGER AS passed
FROM best_attempt a JOIN main.vw_enrollment_dimension e USING (learner_id);

CREATE VIEW main.vw_assignment_performance AS
SELECT a.*, e.cohort_id, e.cohort_name, e.program_name,
    (a.score < 60)::INTEGER AS failed
FROM validated.assignment_submissions a JOIN main.vw_enrollment_dimension e USING (learner_id);

CREATE VIEW main.vw_learner_week_metrics AS
WITH assessments AS (
    SELECT learner_id, week_start, sum(attempts) AS assessment_attempts, sum(passed) AS passed_units,
        count(*) AS assessed_units, sum(best_score) AS assessment_score_total
    FROM main.vw_assessment_performance
    GROUP BY learner_id, week_start
), assignments AS (
    SELECT learner_id, week_start, count(*) AS assignments_due,
        count(*) FILTER (WHERE submitted) AS assignments_submitted
    FROM validated.assignment_submissions
    GROUP BY learner_id, week_start
)
SELECT g.learner_id, g.week_start, e.cohort_id, e.cohort_name, e.program_name, g.learning_hours,
    g.recorded_hours, g.days_since_last_login, g.support_tickets,
    a.sessions_scheduled, a.sessions_attended, coalesce(m.interactions, 0) AS mentor_interactions,
    f.feedback_rating, (i.intervention_name IS NOT NULL)::INTEGER AS interventions,
    coalesce(s.assessment_attempts, 0) AS assessment_attempts,
    coalesce(s.assessed_units, 0) AS assessed_units,
    coalesce(s.passed_units, 0) AS passed_units,
    coalesce(s.assessment_score_total, 0) AS assessment_score_total,
    coalesce(h.assignments_due, 0) AS assignments_due,
    coalesce(h.assignments_submitted, 0) AS assignments_submitted
FROM validated.engagement_events g
JOIN main.vw_enrollment_dimension e USING (learner_id)
LEFT JOIN validated.attendance_events a USING (learner_id, week_start)
LEFT JOIN validated.mentor_interactions m USING (learner_id, week_start)
LEFT JOIN validated.learner_feedback f USING (learner_id, week_start)
LEFT JOIN validated.intervention_history i USING (learner_id, week_start)
LEFT JOIN assessments s USING (learner_id, week_start)
LEFT JOIN assignments h USING (learner_id, week_start);

CREATE VIEW main.vw_academic_kpis AS
SELECT cohort_id, cohort_name, program_name, week_start, count(*) AS learners,
    sum(learning_hours) AS engagement_hours, sum(sessions_scheduled) AS scheduled_sessions,
    sum(sessions_attended) AS attended_sessions, sum(assignments_due) AS assignments_due,
    sum(assignments_submitted) AS assignments_submitted, sum(assessed_units) AS assessed_units,
    sum(passed_units) AS passed_units, count(sessions_scheduled) AS attendance_observed,
    count(*) FILTER (WHERE assignments_due > 0) AS assignment_observed
FROM main.vw_learner_week_metrics
GROUP BY cohort_id, cohort_name, program_name, week_start;

CREATE VIEW main.vw_weekly_engagement AS
SELECT *, main.metric_ratio(attended_sessions, scheduled_sessions) AS attendance_rate,
    main.metric_ratio(assignments_submitted, assignments_due) AS assignment_completion_rate,
    main.metric_ratio(passed_units, assessed_units) AS assessment_pass_rate,
    main.metric_ratio(engagement_hours, learners) AS weekly_learning_hours
FROM main.vw_academic_kpis;

CREATE VIEW main.vw_retention AS
SELECT CAST(weeks.day AS DATE) AS week_start, e.cohort_id, e.cohort_name, e.program_name,
    e.enrollment_date, count(*) AS eligible_learners,
    count(*) FILTER (WHERE e.target_status <> 'Dropped out' OR e.outcome_date > weeks.day) AS retained_learners
FROM main.vw_enrollment_dimension e CROSS JOIN main.demo_clock c
CROSS JOIN LATERAL generate_series(e.enrollment_date, least(e.planned_end_date, c.as_of_date), INTERVAL 7 DAY) weeks(day)
GROUP BY weeks.day, e.cohort_id, e.cohort_name, e.program_name, e.enrollment_date;

-- A parameterized scorecard keeps snapshot counts, matured outcomes and event
-- metrics on independent denominators while sharing definitions with the view.
CREATE MACRO main.cohort_scorecard(p_program, p_cohort, p_start, p_end) AS TABLE
WITH scope AS (
    SELECT coalesce(p_start::DATE, DATE '1900-01-01') AS range_start,
        least(coalesce(p_end::DATE, as_of_date), as_of_date) AS range_end
    FROM main.demo_clock
), counts AS (
    SELECT e.cohort_id, e.cohort_name, e.program_name, e.enrollment_date, e.planned_end_date,
        count(*) AS total_learners,
        count(*) FILTER (WHERE e.outcome_date IS NULL OR e.outcome_date > scope.range_end) AS active_learners,
        count(*) FILTER (WHERE e.planned_end_date <= scope.range_end AND e.outcome_date IS NOT NULL) AS matured_learners,
        count(*) FILTER (WHERE e.planned_end_date <= scope.range_end AND e.target_status = 'Completed') AS completed_learners,
        count(*) FILTER (WHERE e.planned_end_date <= scope.range_end AND e.target_status = 'Dropped out') AS dropped_learners
    FROM main.vw_enrollment_dimension e CROSS JOIN scope
    WHERE (p_program IS NULL OR e.program_name = p_program)
        AND (p_cohort IS NULL OR e.cohort_id = p_cohort OR e.cohort_name = p_cohort)
        AND e.enrollment_date <= scope.range_end AND e.planned_end_date >= scope.range_start
        AND scope.range_start <= scope.range_end
    GROUP BY e.cohort_id, e.cohort_name, e.program_name, e.enrollment_date, e.planned_end_date
), events AS (
    SELECT k.cohort_id, sum(k.learners) AS learner_weeks, sum(k.engagement_hours) AS engagement_hours,
        sum(k.scheduled_sessions) AS scheduled_sessions, sum(k.attended_sessions) AS attended_sessions,
        sum(k.assignments_due) AS assignments_due, sum(k.assignments_submitted) AS assignments_submitted,
        sum(k.assessed_units) AS assessed_units, sum(k.passed_units) AS passed_units
    FROM main.vw_academic_kpis k JOIN counts USING (cohort_id) CROSS JOIN scope
    WHERE k.week_start BETWEEN scope.range_start AND scope.range_end
    GROUP BY k.cohort_id
)
SELECT counts.*, coalesce(events.learner_weeks, 0) AS learner_weeks,
    coalesce(events.engagement_hours, 0) AS engagement_hours,
    coalesce(events.scheduled_sessions, 0) AS scheduled_sessions,
    coalesce(events.attended_sessions, 0) AS attended_sessions,
    coalesce(events.assignments_due, 0) AS assignments_due,
    coalesce(events.assignments_submitted, 0) AS assignments_submitted,
    coalesce(events.assessed_units, 0) AS assessed_units,
    coalesce(events.passed_units, 0) AS passed_units,
    main.metric_ratio(events.attended_sessions, events.scheduled_sessions) AS attendance_rate,
    main.metric_ratio(events.assignments_submitted, events.assignments_due) AS assignment_completion_rate,
    main.metric_ratio(events.passed_units, events.assessed_units) AS assessment_pass_rate,
    main.metric_ratio(counts.completed_learners, counts.matured_learners) AS course_completion_rate,
    main.metric_ratio(counts.dropped_learners, counts.matured_learners) AS dropout_rate,
    main.metric_ratio(events.engagement_hours, events.learner_weeks) AS weekly_learning_hours
FROM counts LEFT JOIN events USING (cohort_id);

CREATE VIEW main.vw_cohort_health AS SELECT * FROM main.cohort_scorecard(NULL, NULL, NULL, NULL);

CREATE VIEW main.vw_dropout_snapshots AS
SELECT e.*,
    e.enrollment_date AS cohort_start_date,
    CAST(CASE WHEN e.target_status = 'Active' THEN c.as_of_date ELSE e.enrollment_date + 21 END AS DATE) AS snapshot_date,
    CASE WHEN e.target_status = 'Active' THEN NULL ELSE (e.target_status = 'Dropped out')::INTEGER END AS dropout_label
FROM main.vw_enrollment_dimension e CROSS JOIN main.demo_clock c;

-- For a historical decision only the four weeks through week four are visible.
-- The current scoring batch uses the same trailing observation-window width.
CREATE VIEW main.vw_dropout_features AS
SELECT s.learner_id, s.cohort_id, s.cohort_name, s.program_name, s.enrollment_date,
    s.cohort_start_date, s.snapshot_date, s.target_status, s.dropout_label,
    main.metric_ratio(sum(w.sessions_attended), sum(w.sessions_scheduled)) AS attendance_rate,
    sum(w.recorded_hours) AS recorded_hours,
    main.metric_ratio(sum(w.assignments_submitted), sum(w.assignments_due)) AS assignment_completion_rate,
    sum(w.assignments_due - w.assignments_submitted)::INTEGER AS overdue_assignments,
    main.metric_ratio(sum(w.assessment_score_total), sum(w.assessed_units)) AS assessment_score,
    sum(w.assessment_attempts)::INTEGER AS assessment_attempts,
    arg_max(w.days_since_last_login, w.week_start) AS days_since_last_login,
    avg(w.learning_hours) AS weekly_learning_hours,
    sum(w.mentor_interactions)::INTEGER AS mentor_interactions,
    sum(w.support_tickets)::INTEGER AS support_tickets,
    avg(w.feedback_rating) AS feedback_rating,
    avg(w.learning_hours) FILTER (WHERE w.week_start >= s.snapshot_date - 7)
        - avg(w.learning_hours) FILTER (WHERE w.week_start < s.snapshot_date - 7) AS engagement_trend,
    sum(w.interventions)::INTEGER AS previous_interventions,
    count(w.week_start)::INTEGER AS observed_weeks,
    min(w.week_start) AS feature_window_start,
    max(w.week_start) AS feature_window_end,
    s.snapshot_date + 56 AS horizon_end_date
FROM main.vw_dropout_snapshots s LEFT JOIN main.vw_learner_week_metrics w
    ON s.learner_id = w.learner_id AND w.week_start BETWEEN s.snapshot_date - 21 AND s.snapshot_date
GROUP BY s.learner_id, s.cohort_id, s.cohort_name, s.program_name, s.enrollment_date,
    s.cohort_start_date, s.snapshot_date, s.target_status, s.dropout_label;

CREATE VIEW main.vw_learner_360 AS
SELECT f.*, e.learner_name, e.outcome_date, e.planned_end_date
FROM main.vw_dropout_features f JOIN main.vw_enrollment_dimension e USING (learner_id);

CREATE VIEW main.vw_intervention_candidates AS
SELECT learner_id, learner_name, cohort_id, cohort_name, program_name, snapshot_date,
    attendance_rate, days_since_last_login, overdue_assignments, assessment_score,
    support_tickets, previous_interventions, engagement_trend
FROM main.vw_learner_360
WHERE target_status = 'Active';
