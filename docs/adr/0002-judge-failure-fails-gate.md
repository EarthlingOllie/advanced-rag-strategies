# Any judge failure fails the eval gate

A quality-metric sample that ends unscored (judge exception, unparseable output or NaN) fails the eval gate instead of being dropped from the mean. Dropping it would compute the mean over fewer samples and could hide a regression, and judge-level retries could do the same. Only transport errors (rate limits, timeouts) are retried, by LiteLLM with backoff, before the gate sees a result.
