# Data

## Option chains (`sample/`)

End-of-day option quotes from DoltHub's
[`post-no-preference/options`](https://www.dolthub.com/repositories/post-no-preference/options)
database, table `option_chain`, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The files here
are unmodified rows from that table, selected by date and symbol:

| file | rows |
|---|---|
| `MU_2026-11-20.csv`, `SPY_2026-11-20.csv`, `NVDA_2026-11-20.csv` | every listed row for that symbol on 20 Nov 2026 |
| `MU_monthly.csv` | MU on the first trading day of each month, Oct 2024 to Nov 2026 |

The `vol`, `delta`, `gamma`, `theta`, `vega` and `rho` columns are the
database's own figures. This library never uses them as inputs; the tests
compare against them.

Because the source is CC BY-SA, the sample files and anything derived from them
(the figures and `figures/mu_monthly_skew.csv`) are shared under the same
licence. The code is MIT.

To pull other dates or symbols, see `scripts/fetch_dolthub.py`.

## Discount rates (`tbill_13wk.csv`)

The 13-week bill's bank discount yield from the U.S. Treasury's Daily Treasury
Bill Rates, closing quote, January 2024 onward. U.S. government data, public
domain.
