# Changelog

## 1.0.0

First public version.

- `company_months`: 191,247 company-months for 3,873 companies, January 2010 to June 2025, with 14 financial features, the 12-month bankruptcy label, a chronological split and links to the source filings.
- `companies`: name, industry, state and tickers for each company.
- `bankruptcy_events`: 929 bankruptcy petitions with date, chapter, court, case number and source document; 269 of them produce the positive labels.
- Data and documentation are released under CC0 1.0; code under MIT.

Changes made before publication, on top of the audit package frozen in October 2026 (159,972 rows):

- Read 5,808 more 10-K cover pages from SEC EDGAR, which closes a coverage gap from March 2018 to July 2019 (18,788 rows added, 8 removed).
- A label of 0 is now confirmed by a periodic report filed within 190 days after the 12-month window, instead of 90 days. This restores the November rows of companies with a December year end (12,495 rows added).
- `companies` no longer has the columns `n_positive_months` and `n_bankruptcy_events`; `exchanges` lists each exchange once.
- Every event in `bankruptcy_events` now has a `source_url`; missing links and filing dates are filled from the first supporting accession.
- New file `docs/coverage_by_month.csv`.
