
WITH base AS (
 SELECT o.order_id,c.customer_unique_id,c.customer_state,
 o.order_purchase_timestamp AS purchased,o.order_estimated_delivery_date AS promised,
 o.order_delivered_customer_date AS delivered,o.order_status
 FROM orders o JOIN customers c ON o.customer_id=c.customer_id
), times AS (
 SELECT customer_unique_id,purchased,COUNT(*) AS n
 FROM base WHERE purchased IS NOT NULL GROUP BY customer_unique_id,purchased
), history AS (
 SELECT customer_unique_id,purchased,
 COALESCE(SUM(n) OVER (PARTITION BY customer_unique_id ORDER BY purchased ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),0) AS prior_orders,
 LAG(purchased) OVER (PARTITION BY customer_unique_id ORDER BY purchased) AS previous_purchase
 FROM times
)
SELECT b.*, CAST(strftime('%H',b.purchased) AS INTEGER) AS purchase_hour,
 CAST(strftime('%w',b.purchased) AS INTEGER) AS purchase_weekday,
 CAST(strftime('%m',b.purchased) AS INTEGER) AS purchase_month,
 CAST(julianday(date(b.promised))-julianday(date(b.purchased)) AS INTEGER) AS promised_days,
 h.prior_orders, julianday(b.purchased)-julianday(h.previous_purchase) AS days_since_prior_order
 FROM base b JOIN history h ON b.customer_unique_id=h.customer_unique_id AND b.purchased=h.purchased
