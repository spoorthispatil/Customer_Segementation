-- ============================================================
-- QUERY 3: Revenue Metrics — MoM Growth, LTV, ARPU
-- ============================================================
-- Computes:
--   1. Monthly revenue with MoM growth rate
--   2. Cumulative LTV by acquisition channel
--   3. ARPU (Average Revenue Per User) by plan tier
--   4. Revenue concentration (top-decile customers)
-- ============================================================

-- 1. Monthly revenue + MoM growth
WITH monthly_revenue AS (
    SELECT
        strftime('%Y-%m', order_date)    AS month,
        COUNT(DISTINCT user_id)          AS paying_users,
        COUNT(order_id)                  AS order_count,
        ROUND(SUM(amount), 2)            AS revenue,
        ROUND(AVG(amount), 2)            AS avg_order_value
    FROM orders
    WHERE status = 'completed'
    GROUP BY month
)
SELECT
    month,
    paying_users,
    order_count,
    revenue,
    avg_order_value,
    LAG(revenue) OVER (ORDER BY month)  AS prev_month_revenue,
    ROUND(
        100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
              / NULLIF(LAG(revenue) OVER (ORDER BY month), 0),
    1)                                  AS mom_growth_pct
FROM monthly_revenue
ORDER BY month;

-- ============================================================
-- 2. Cumulative LTV by acquisition channel
-- ============================================================
WITH user_revenue AS (
    SELECT
        o.user_id,
        u.channel,
        SUM(o.amount) AS total_spend
    FROM orders o
    JOIN users u USING (user_id)
    WHERE o.status = 'completed'
    GROUP BY o.user_id, u.channel
)
SELECT
    channel,
    COUNT(user_id)              AS customers,
    ROUND(AVG(total_spend), 2)  AS avg_ltv,
    ROUND(MAX(total_spend), 2)  AS max_ltv,
    ROUND(SUM(total_spend), 2)  AS total_revenue
FROM user_revenue
GROUP BY channel
ORDER BY avg_ltv DESC;

-- ============================================================
-- 3. ARPU by plan tier
-- ============================================================
WITH plan_revenue AS (
    SELECT
        u.plan,
        u.user_id,
        COALESCE(SUM(o.amount), 0) AS user_revenue
    FROM users u
    LEFT JOIN orders o ON u.user_id = o.user_id AND o.status = 'completed'
    GROUP BY u.plan, u.user_id
)
SELECT
    plan,
    COUNT(user_id)                                  AS total_users,
    SUM(CASE WHEN user_revenue > 0 THEN 1 ELSE 0 END) AS paying_users,
    ROUND(100.0 * SUM(CASE WHEN user_revenue > 0 THEN 1 ELSE 0 END)
               / COUNT(user_id), 1)                 AS conversion_pct,
    ROUND(AVG(CASE WHEN user_revenue > 0 THEN user_revenue END), 2) AS arpu_paying,
    ROUND(AVG(user_revenue), 2)                     AS arpu_all_users
FROM plan_revenue
GROUP BY plan
ORDER BY arpu_paying DESC;

-- ============================================================
-- 4. Revenue concentration — top 10% of customers
-- ============================================================
WITH user_totals AS (
    SELECT
        user_id,
        SUM(amount) AS total_revenue
    FROM orders
    WHERE status = 'completed'
    GROUP BY user_id
),
percentiles AS (
    SELECT
        user_id,
        total_revenue,
        NTILE(10) OVER (ORDER BY total_revenue DESC) AS decile
    FROM user_totals
)
SELECT
    decile,
    COUNT(user_id)              AS customers,
    ROUND(SUM(total_revenue),2) AS revenue,
    ROUND(
        100.0 * SUM(total_revenue) / (SELECT SUM(amount) FROM orders WHERE status='completed'),
    1)                          AS revenue_share_pct
FROM percentiles
GROUP BY decile
ORDER BY decile;
