# Changelog

## 1.1.0

Two bankruptcy petitions that the dataset did not have are added. No existing row changes.

- `bankruptcy_events`: 931 petitions (was 929). Added: AgileThought, Inc., Chapter 11 on 28 August 2023, and CEC Entertainment, Inc., Chapter 11 in June 2020. Both companies reported the petition in a Form 8-K without Item 1.03, which the original search relied on.
- `company_months`: 191,259 rows (was 191,247). The 12 new rows are AgileThought from August 2022 to July 2023, all positive, all in the `test` split. They had been left out because the company's outcome was unknown. The `test` split now has 80,191 rows, 1,224 positive rows and 137 companies with a bankruptcy (was 80,179, 1,212 and 136).
- `companies`: `last_month` and `n_months` of AgileThought change accordingly.
- Baseline in the README: gradient boosting on `test` is 0.823 ROC AUC (was 0.824). The other baseline figures are the same to three decimals.
- The petitions were found by an audit in December 2026: a language model was asked, by name, which of the 3,873 companies it remembered as bankrupt, and every answer the dataset could not confirm was checked against the company's SEC filings. The audit also read the 12 Forms 8-K with Item 1.03 that the original review had not judged; none reports a petition by a company of the dataset.
- `scripts/build_release.py` applies the added petitions from the new file `scripts/event_additions.csv`. Its default for `--updates` now matches the layout of the audit archive.
- The audit archive attached to release 1.0.0 is unchanged and still the input of the build.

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
