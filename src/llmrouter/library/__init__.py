"""Model library (phase 3, not implemented yet).

* Model profiles: tier (from the training data, ``experiments/<router>/tiers.json``, or from
  Quick measure), maths score, price, latency, mean tokens per answer, source and date.
* Connection test and Quick measure: 50-100 general questions picked from the tier data (the
  most tier-discriminating ones) + 20 GSM8K questions, mapped onto the training scale with
  3-5 anchor models; background job with progress, 429 back-off and ``max_tokens``.
* Role suggestions (Math by name patterns, Small / Strong by tier and price) and the
  configuration checks (mandatory errors live in ``routing.roles.RoleConfig.validate``).

Design: ``docs/thiet-ke-3-vai-tro.md``, section "Thư viện model và Đo nhanh".
"""
