# Financial Analytics using Snowflake
Kavana P R | 1BY23CB028

Five NSE equities, NIFTY 50 and Bitcoin, November 2022–October 2025.

## Reproduction
1. Install dependencies: `pip install -r requirements.txt`.
2. Run `python financial_analytics.py download` (or use the original CSV).
3. Execute the setup statements at the top of `snowflake_queries.sql` in Snowflake.
4. Run `python financial_analytics.py upload` (replaces ALL_PRICES).
5. Execute the remaining SQL statements in Snowflake.
6. Run `python financial_analytics.py analyse` to generate charts and portfolio results.

Credentials are entered interactively and are not stored in source code. The Python script consolidates the original notebook cells into a command-line workflow. Portfolio results are simulated approximations, using seed 28, 200,000 candidates, 45% weight cap and 6.8% risk-free rate. Bitcoin is aligned to NSE dates. VaR uses a linear log-return loss approximation and square-root-of-time scaling.
