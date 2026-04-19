-- ============================================================
-- QUERY 4: Churn Risk Scoring
-- ============================================================
-- Labels each active user as Low / Medium / High churn risk
-- based on:
--   - Days since last order (recency)
--   - Order frequency decline (last 90 vs prior 90 days)
--   - Whether they've ever contacted support (proxy: refund rate)
--
-- Output is a ranked at-risk table ready for CRM export.
-- ============================================================

WITH last_order AS (
    SELECT
        user_id,
        MAX(order_date)                             AS last_order_date,
        COUNT(order_id)                             AS total_orders,
        ROUND(SUM(amount), 2)                       AS total_spend
    FROM orders
    WHERE status = 'completed'
    GROUP BY user_id
),

recent_orders AS (
    -- Orders in last 90 days
    SELECT user_id, COUNT(*) AS orders_last_90d
    FROM orders
    WHERE status = 'completed'
      AND order_date >= DATE('2023-12-31', '-90 days')
    GROUP BY user_id
),

prior_orders AS (
    -- Orders in the 90 days before that (days 91-180 ago)
    SELECT user_id, COUNT(*) AS orders_prior_90d
    FROM orders
    WHERE status = 'completed'
      AND order_date BETWEEN DATE('2023-12-31', '-180 days')
                         AND DATE('2023-12-31', '-91 days')
    GROUP BY user_id
),

refund_rate AS (
    SELECT
        user_id,
        ROUND(1.0 * SUM(CASE WHEN status='refunded' THEN 1 ELSE 0 END)
                  / COUNT(*), 2)                    AS refund_rate
    FROM orders
    GROUP BY user_id
),

scored AS (
    SELECT
        lo.user_id,
        u.plan,
        u.channel,
        lo.last_order_date,
        CAST(julianday('2023-12-31') - julianday(lo.last_order_date) AS INTEGER) AS days_since_order,
        lo.total_orders,
        lo.total_spend,
        COALESCE(ro.orders_last_90d,  0) AS orders_last_90d,
        COALESCE(po.orders_prior_90d, 0) AS orders_prior_90d,
        COALESCE(rr.refund_rate,      0) AS refund_rate,
        -- Churn score: weighted sum of risk signals (0-100)
        ROUND(
            LEAST(100,
                (CAST(julianday('2023-12-31') - julianday(lo.last_order_date) AS REAL) / 3.65)  -- max 100 at 365d
                + CASE WHEN COALESCE(ro.orders_last_90d,0) < COALESCE(po.orders_prior_90d,1)
                       THEN 15 ELSE 0 END
                + COALESCE(rr.refund_rate, 0) * 20
            ), 1)                                                               AS churn_score
    FROM last_order lo
    JOIN users u USING (user_id)
    LEFT JOIN recent_orders ro USING (user_id)
    LEFT JOIN prior_orders  po USING (user_id)
    LEFT JOIN refund_rate   rr USING (user_id)
)

SELECT
    user_id,
    plan,
    channel,
    last_order_date,
    days_since_order,
    total_orders,
    ROUND(total_spend, 2)   AS total_spend_gbp,
    orders_last_90d,
    orders_prior_90d,
    refund_rate,
    churn_score,
    CASE
        WHEN churn_score >= 60 THEN 'HIGH'
        WHEN churn_score >= 30 THEN 'MEDIUM'
        ELSE                        'LOW'
    END                     AS churn_risk
FROM scored
ORDER BY churn_score DESC;
