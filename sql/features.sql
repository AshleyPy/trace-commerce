-- BigQuery Standard SQL template; replace project.dataset.orders.
-- @cutoff is a TIMESTAMP. Table must contain completed orders only.
SELECT customer_id,
 TIMESTAMP_DIFF(@cutoff, MAX(timestamp), SECOND)/86400.0 AS recency,
 COUNT(DISTINCT order_id) AS frequency,
 SUM(amount) AS monetary,
 TIMESTAMP_DIFF(@cutoff, MIN(timestamp), SECOND)/86400.0 AS tenure
FROM `project.dataset.orders`
WHERE timestamp < @cutoff
GROUP BY customer_id;
