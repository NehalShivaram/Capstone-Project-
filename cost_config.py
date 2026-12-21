"""Cost-model assumptions (task 5.1, both team members).

These numbers are ILLUSTRATIVE assumptions, not bank data. The dataset has no costs or
revenues, so the project uses a simple, transparent model that can be changed here:

    net value of a campaign = SUBSCRIPTION_VALUE x subscriptions - CALL_COST x calls made

Because the real values are unknown, the analysis also shows a sensitivity range
(VALUE_RATIOS = value of one subscription divided by the cost of one call).
"""
CALL_COST = 5.0               # euro cost of one call attempt (agent time, telephony)
SUBSCRIPTION_VALUE = 100.0    # euro net value of one new term-deposit subscription
VALUE_RATIOS = [5, 10, 20, 40, 80]   # sensitivity: subscription value / call cost
TARGET_SHARES = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]  # share of subscribers to reach
EXPECTED_CALLS_PER_CUSTOMER = 2.8    # about the historical average (2.76 calls per customer)
