-- ============================================================
-- QUERY 2: Conversion Funnel Analysis
-- ============================================================
-- Measures drop-off at each stage of the purchase funnel:
--   page_view → add_to_cart → checkout → purchase
--
-- Outputs:
--   - Absolute user count per stage
--   - Conversion rate from previous stage
--   - Overall conversion rate from top of funnel
--   - Breakdown by acquisition channel
--
-- Business use: identify the highest-impact funnel leak to
-- prioritise product/UX investment.
-- ============================================================

WITH funnel_stages AS (
    SELECT
        user_id,
        MAX(CASE WHEN event_type = 'page_view'   THEN 1 ELSE 0 END) AS did_view,
        MAX(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS did_cart,
        MAX(CASE WHEN event_type = 'checkout'    THEN 1 ELSE 0 END) AS did_checkout,
        MAX(CASE WHEN event_type = 'purchase'    THEN 1 ELSE 0 END) AS did_purchase
    FROM events
    GROUP BY user_id
),

funnel_with_channel AS (
    SELECT
        fs.*,
        u.channel
    FROM funnel_stages fs
    JOIN users u USING (user_id)
),

-- Overall funnel
overall AS (
    SELECT
        'ALL'                           AS channel,
        SUM(did_view)                   AS page_views,
        SUM(did_cart)                   AS add_to_carts,
        SUM(did_checkout)               AS checkouts,
        SUM(did_purchase)               AS purchases,
        ROUND(100.0 * SUM(did_cart)     / NULLIF(SUM(did_view),0),    1) AS view_to_cart_pct,
        ROUND(100.0 * SUM(did_checkout) / NULLIF(SUM(did_cart),0),    1) AS cart_to_checkout_pct,
        ROUND(100.0 * SUM(did_purchase) / NULLIF(SUM(did_checkout),0),1) AS checkout_to_purchase_pct,
        ROUND(100.0 * SUM(did_purchase) / NULLIF(SUM(did_view),0),    1) AS overall_conversion_pct
    FROM funnel_with_channel
),

-- Per-channel funnel
by_channel AS (
    SELECT
        channel,
        SUM(did_view)                   AS page_views,
        SUM(did_cart)                   AS add_to_carts,
        SUM(did_checkout)               AS checkouts,
        SUM(did_purchase)               AS purchases,
        ROUND(100.0 * SUM(did_cart)     / NULLIF(SUM(did_view),0),    1) AS view_to_cart_pct,
        ROUND(100.0 * SUM(did_checkout) / NULLIF(SUM(did_cart),0),    1) AS cart_to_checkout_pct,
        ROUND(100.0 * SUM(did_purchase) / NULLIF(SUM(did_checkout),0),1) AS checkout_to_purchase_pct,
        ROUND(100.0 * SUM(did_purchase) / NULLIF(SUM(did_view),0),    1) AS overall_conversion_pct
    FROM funnel_with_channel
    GROUP BY channel
)

SELECT * FROM overall
UNION ALL
SELECT * FROM by_channel
ORDER BY channel;
