-- ============================================================
-- QUERY 1: Monthly Cohort Retention Analysis
-- ============================================================
-- Groups users by their signup month (cohort), then tracks
-- what % of each cohort placed an order in each subsequent
-- month (month 0 = signup month, month 1 = month after, etc.)
--
-- Business use: identify which acquisition cohorts retain best
-- and at what month users typically churn.
-- ============================================================

WITH cohort_base AS (
    -- Assign each user to their signup cohort (year-month)
    SELECT
        user_id,
        strftime('%Y-%m', signup_date)          AS cohort_month,
        DATE(signup_date, 'start of month')     AS cohort_start
    FROM users
),

user_orders AS (
    -- Get each user's first order date per calendar month
    SELECT
        user_id,
        DATE(order_date, 'start of month')      AS order_month
    FROM orders
    WHERE status = 'completed'
    GROUP BY user_id, order_month
),

cohort_activity AS (
    -- Calculate months since cohort start for each order
    SELECT
        cb.cohort_month,
        cb.user_id,
        CAST(
            (julianday(uo.order_month) - julianday(cb.cohort_start)) / 30.44
        AS INTEGER)                             AS month_number
    FROM cohort_base cb
    JOIN user_orders uo USING (user_id)
    WHERE month_number BETWEEN 0 AND 11
),

cohort_sizes AS (
    SELECT cohort_month, COUNT(DISTINCT user_id) AS cohort_size
    FROM cohort_base
    GROUP BY cohort_month
),

retention_counts AS (
    SELECT
        cohort_month,
        month_number,
        COUNT(DISTINCT user_id) AS active_users
    FROM cohort_activity
    GROUP BY cohort_month, month_number
)

SELECT
    r.cohort_month,
    cs.cohort_size,
    r.month_number,
    r.active_users,
    ROUND(100.0 * r.active_users / cs.cohort_size, 1) AS retention_pct
FROM retention_counts r
JOIN cohort_sizes cs USING (cohort_month)
ORDER BY r.cohort_month, r.month_number;
