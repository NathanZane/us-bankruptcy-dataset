# US Bankruptcy Dataset

A monthly panel of US public companies with financial ratios and a label that says whether the company filed for bankruptcy in the following 12 months. It is built from SEC EDGAR filings and is meant for credit risk, default prediction and financial distress research.

Each row is one company at one month end. The features use only filings that were public by that date, and every row links back to the SEC filing its numbers came from.

| | |
| --- | --- |
| Rows (company-months) | 191,259 |
| Companies | 3,873 |
| Period | January 2010 to June 2025 |
| Positive rows (bankruptcy within 12 months) | 2,352 (1.2%) |
| Bankruptcies behind the positive rows | 270 (Chapter 11: 248, Chapter 7: 21, Chapter 15: 1) |
| Features | 14 financial ratios and amounts |
| Size | about 7 MB (Parquet) |

## Files

| File | Rows | What it is |
| --- | --- | --- |
| [`data/company_months.parquet`](data/company_months.parquet) (also `.csv.gz`) | 191,259 | The main table: features, label, split and source filings |
| [`data/companies.parquet`](data/companies.parquet) (also `.csv`) | 3,873 | One row per company: name, industry (SIC), state, tickers |
| [`data/bankruptcy_events.parquet`](data/bankruptcy_events.parquet) (also `.csv`) | 931 | One row per bankruptcy petition found: date, chapter, court, case number, source document. 270 of them produce the positive rows |
| [`docs/data_dictionary.csv`](docs/data_dictionary.csv) | | Every column of every table, with type and description |
| [`docs/coverage_by_month.csv`](docs/coverage_by_month.csv) | | Rows and positive rows for each month |
| [`data/summary.json`](data/summary.json) | | The counts quoted in this README, written by the build script |
| [`data/SHA256SUMS`](data/SHA256SUMS) | | Checksums of the data files |

## Quick start

### Python

```python
import pandas as pd

base = "https://raw.githubusercontent.com/NathanZane/us-bankruptcy-dataset/main/data/"
df = pd.read_parquet(base + "company_months.parquet")
companies = pd.read_parquet(base + "companies.parquet")
events = pd.read_parquet(base + "bankruptcy_events.parquet")

train = df[df["split"] == "train"]
test = df[df["split"] == "test"]
print(train["bankrupt_within_12m"].mean())   # 0.0083
```

A few rows for one company (Aceto Corp, which filed for Chapter 11 on 19 February 2019):

```text
       cik  month_end      split  bankrupt_within_12m  log_total_assets  liabilities_to_assets  current_ratio
0000002034 2017-09-30      train                    0            20.763                  0.608          2.128
0000002034 2017-10-31 refit_only                    0            20.763                  0.608          2.128
0000002034 2018-06-30 refit_only                    1            20.538                  0.755          1.121
0000002034 2018-07-31 refit_only                    1            20.538                  0.755          1.121
```

Add company names and industries:

```python
named = df.merge(companies[["cik", "company_name", "sic", "sic_description"]], on="cik")
```

List the bankruptcies behind the positive labels:

```python
events[events["used_in_labels"]][["petitioner_name", "event_date", "chapter", "court", "source_url"]]
```

Open the SEC filing a row's numbers came from:

```python
row = df.iloc[0]
accession = row["balance_sheet_accession"]            # 0001188112-11-003086 for the first row
url = f"https://www.sec.gov/Archives/edgar/data/{int(row['cik'])}/{accession.replace('-', '')}/{accession}-index.htm"
```

### R

Run from the repository root:

```r
library(arrow)
df <- read_parquet("data/company_months.parquet")
table(df$split, df$bankrupt_within_12m)
```

### DuckDB / SQL

Run from the repository root:

```sql
SELECT split, count(*) AS n_rows, count(DISTINCT cik) AS companies, sum(bankrupt_within_12m) AS positives
FROM 'data/company_months.parquet'
GROUP BY split;
```

### A first model

[`examples/baseline.py`](examples/baseline.py) fits two models on the train split and scores them on validation and test:

```text
python examples/baseline.py
```

| Model | Split | ROC AUC | Average precision |
| --- | --- | --- | --- |
| Logistic regression | validation | 0.878 | 0.089 |
| Logistic regression | test | 0.810 | 0.067 |
| Gradient boosting | validation | 0.838 | 0.108 |
| Gradient boosting | test | 0.823 | 0.065 |

A random ranking scores an average precision of about 0.015 on test, the share of positive rows.

## The label

`bankrupt_within_12m` is 1 if the company itself filed a bankruptcy petition under Chapter 7, 11 or 15 of the US Bankruptcy Code within the 12 calendar months after `month_end`, and 0 otherwise.

- A company that goes bankrupt has up to 12 positive rows, one for each month in the year before the petition. Many have fewer, because not every month of that year meets the inclusion rules: 90 of the 270 bankrupt companies have all 12. Count companies or events, not rows, when you report how many bankruptcies a model saw.
- The company's rows stop at the petition. There are no rows for a company during or after its bankruptcy.
- Only a petition by the SEC registrant counts. A bankruptcy of a subsidiary alone leaves the parent's label at 0, even when the parent reported it in its own filings (for example National CineMedia in 2023).
- Bankruptcies were identified from the companies' own SEC filings and checked against the source document. The search relied on Form 8-K, Item 1.03 ("Bankruptcy or Receivership"). A petition that a company reported only under other items can be missed; two such petitions were found later and added in version 1.1.0 (see Limitations). The supporting document is in `bankruptcy_events.source_url`.
- The label covers bankruptcy petitions only. Other credit events (missed payments, distressed exchanges, delistings) are not labelled.
- A 0 means "no petition was found and the company was still filing reports after the 12 months", not "unknown". Rows where this could not be confirmed are left out.
- Labels use petitions filed up to June 2026.

## Splits

The `split` column gives a ready-made chronological split.

| Split | Months | Rows | Companies | Positive rows | Companies with a bankruptcy |
| --- | --- | --- | --- | --- | --- |
| `train` | 2010-01 to 2017-09 | 70,607 | 1,904 | 589 | 70 |
| `validation` | 2019-01 to 2020-09 | 23,733 | 1,759 | 371 | 57 |
| `test` | 2022-01 to 2025-06 | 80,191 | 2,731 | 1,224 | 137 |
| `refit_only` | 2017-10 to 2018-12 | 16,728 | 1,407 | 168 | 27 |

- The gaps between splits are deliberate. A label looks 12 months ahead, so the months just before a split boundary are held out to stop information leaking across it. This is why October 2020 to December 2021 has no rows.
- `refit_only` rows belong to neither train nor validation. Five of them fall in August and September 2017: their label was confirmed only after the training cut-off of 31 December 2018.
- `in_final_refit` marks the 111,068 rows (months up to September 2020) that can be used to refit a chosen model before scoring the test split. It covers `train`, `validation` and `refit_only`; do not add it to the other splits when counting.
- The same company can appear in more than one split. `first_seen_in_test` marks test rows of companies that have no row in the refit data.

## Features

All features are computed from XBRL financial statement data in 10-K and 10-Q filings. Balance sheet items come from the latest quarterly or annual filing available at `month_end`; income and cash flow items come from the latest annual report.

| Column | Definition | Missing |
| --- | --- | --- |
| `log_total_assets` | Natural log of total assets (USD) | 0% |
| `liabilities_to_assets` | Total liabilities / total assets | 0% |
| `cash_to_assets` | Cash and cash equivalents / total assets | 10% |
| `working_capital_to_assets` | (Current assets - current liabilities) / total assets | 3% |
| `current_ratio` | Current assets / current liabilities | 3% |
| `equity_to_assets` | Stockholders' equity attributable to the parent / total assets | 28% |
| `negative_equity` | 1 if that equity is negative, 0 if not | 28% |
| `net_income_to_assets` | Annual net income attributable to the parent / total assets | 24% |
| `operating_margin` | Annual operating income / annual revenue | 47% |
| `operating_cash_flow_to_assets` | Annual operating cash flow / total assets | 29% |
| `net_loss` | 1 if annual net income is negative, 0 if not | 24% |
| `capex_to_assets` | Annual capital expenditure / total assets | 44% |
| `revenue_usd` | Annual revenue (USD) | 39% |
| `interest_expense_usd` | Annual interest expense (USD) | 62% |

- A missing value means the company did not report that exact item in a usable form. It never means zero. Missingness itself is informative, so consider adding indicator columns.
- The definitions are deliberately strict: a value is used only when the filing reports the specific XBRL concept, with no substitutes. This is why some features are often missing.
- The ratios are raw and contain extreme values. Clip or transform them, using statistics from the training rows only.
- Annual features can be more than a year old at `month_end`. `annual_period_end` and `balance_sheet_period_end` give the age of each row's numbers.
- The XBRL concept behind each feature is given in [`docs/data_dictionary.csv`](docs/data_dictionary.csv).

### Columns that are not features

Only the 14 columns above are meant as model inputs. Do not feed these to a model:

- In `company_months`: `bankruptcy_event_id` (it is the outcome), `split`, `in_final_refit` and `first_seen_in_test`.
- Everything in `companies`. It is a snapshot from October 2026, and several columns reflect what happened later. For example, `tickers` is empty for 94% of the companies that went bankrupt and for 38% of the others, and `last_month` and `n_months` are short for companies that left the panel.

## Which companies are included

A company-month is included when all of these hold:

1. The company files financial statements with the SEC in XBRL and reports both total assets and total liabilities.
2. Its latest annual report, no more than a year old, indicates that it has common equity listed on a US national exchange, is not a shell company and is not classified as a financial company (SIC 6000 to 6999).
3. The 12 months after `month_end` could be followed up: either a petition was found, or the company filed a periodic report after the 12 months.

Coverage grows over time because the evidence used for rule 2 is richer in recent filings. Until mid-2019 it is read from the cover page of each 10-K; from mid-2019 it is tagged data in the filing.

| Year | Rows | Companies | Positive rows |
| --- | --- | --- | --- |
| 2010 | 1,544 | 251 | 0 |
| 2011 | 5,467 | 899 | 56 |
| 2012 | 9,953 | 1,039 | 67 |
| 2013 | 10,425 | 1,069 | 75 |
| 2014 | 10,853 | 1,131 | 134 |
| 2015 | 11,483 | 1,194 | 119 |
| 2016 | 11,501 | 1,211 | 101 |
| 2017 | 12,627 | 1,264 | 53 |
| 2018 | 13,482 | 1,367 | 152 |
| 2019 | 13,702 | 1,599 | 257 |
| 2020 (to September) | 10,031 | 1,513 | 114 |
| 2022 | 22,708 | 2,320 | 336 |
| 2023 | 23,687 | 2,308 | 495 |
| 2024 | 22,759 | 2,232 | 315 |
| 2025 (to June) | 11,037 | 2,067 | 78 |

[`docs/coverage_by_month.csv`](docs/coverage_by_month.csv) has the same counts for each month.

## Limitations

Read these before drawing conclusions.

- **Not a census.** The dataset does not contain every US listed company, and the rules above are applied to what the SEC filings show. Do not use it to estimate the bankruptcy rate of the whole market.
- **Coverage is uneven over time.** There are about 250 companies in 2010, 1,000 to 1,400 from 2012 to 2018 and 2,000 to 2,300 from 2022. A cover page that the parser could not read with certainty leaves the company out for that year, so most companies have gaps in their run of months.
- **Bankruptcies are those found in SEC filings.** A company that stopped filing before it went bankrupt can be missed. The review of each event was AI-assisted, and events were not checked independently against court dockets. In a check against a public list of large bankruptcies, 99 of 101 testable petitions were present and the other two were subsidiary-only cases.
- **A petition reported without Item 1.03 can be missing, and with it positive rows.** The search for petitions relied on Form 8-K, Item 1.03. In December 2026 an audit found two petitions that the companies had reported only under other items: AgileThought, Inc. (28 August 2023) and CEC Entertainment, Inc. (June 2020). Both are in `bankruptcy_events` since version 1.1.0. Such a miss does not turn a positive row into a 0. It removes rows: without a known petition and without a later report, the months before the bankruptcy could not be labelled and were left out (inclusion rule 3). For AgileThought that was 12 months, now included as positive rows. The audit asked a language model which companies it remembered as bankrupt and checked every answer against SEC filings, so it could only find cases the model remembers; it remembered 80% of the bankruptcies already in the dataset. Other petitions of this kind may still be missing.
- **Event details are less reliable than event dates.** In a sample of 30 events the company, date and chapter were right in all 30, but court or case number was missing or could not be confirmed from the cited document in several. 384 events have no case number. A few petitions appear twice in `bankruptcy_events` under different event ids; this does not affect the labels.
- **Early years are thin.** 2010 has 251 companies and no positive rows; the train split has 70 bankrupt companies.
- **Hand-reviewed listing evidence.** For about 1% of rows, mostly in 2018 and 2019, the listing evidence in rule 2 was reviewed case by case instead of being read by the parser. These rows hold 3% of the positive rows (13% in `validation`), because bankruptcy cases were reviewed first.
- **Company details are a snapshot.** `companies` holds the name, SIC code, state and tickers as the SEC listed them in October 2026, not as they were at each `month_end`. The name is the latest name of the SEC registrant number, which can differ from the name in the panel years. 64 companies in the panel now carry a financial SIC code although they did not at the time.
- **Rows are not independent.** Consecutive months of one company are almost identical, and positive rows come in runs of up to 12. Use company-level resampling for confidence intervals.
- **The test period has been looked at.** Models were evaluated on it while the dataset was being built, so it is not an untouched holdout.
- **No market data and no text.** There are no prices, ratings or filing text.
- **Filing dates, not original bytes.** Availability is based on SEC filing dates. Whether exactly the same file was online on that day is not verified.

This dataset is for research. It is not investment advice and it is not produced or endorsed by the SEC.

## Checking a row

Every number can be traced:

1. `balance_sheet_accession` and `annual_accession` identify the SEC filings behind a row's features. The snippet above turns an accession number into an EDGAR link.
2. `bankruptcy_event_id` links a positive row to `bankruptcy_events`, where `source_url` points to the document that reports the petition and `case_number` and `court` identify the case.
3. [`scripts/build_release.py`](scripts/build_release.py) shows how these tables are derived from the audit archive, including the consistency checks that run on every build.

A separate **audit archive** (about 1.4 GB) is attached to [release 1.0.0](https://github.com/NathanZane/us-bankruptcy-dataset/releases/tag/v1.0.0) for anyone who wants to go deeper. Later versions are built from the same archive. It holds the full candidate frame of 4.1 million company-months with the reason each one was included or excluded, the raw financial facts selected from each filing, and metadata for about 2 million filings. The column names in the archive are the original working names; `docs/data_dictionary.csv` maps them to the names used here.

### Three updates on top of the audit package

The archive's main tables were frozen in October 2026 with 159,972 usable rows. This version adds 31,295 rows and removes 8, through three changes applied by the build script. The first two are kept as separate files in the archive's `updates` folder, the third is [`scripts/event_additions.csv`](scripts/event_additions.csv) in this repository:

- **More 10-K cover pages (18,788 rows).** The cover pages of 5,808 annual reports filed from 2017 to mid-2019 had not been read, which left March 2018 to July 2019 with only 56 to 357 rows a month. They were downloaded from SEC EDGAR and read with the same parser and the same rules as before. The 8 removed rows are months where a newly read cover page replaced older evidence and did not confirm the listing.
- **Longer confirmation window for label 0 (12,495 rows).** A 0 used to require a periodic report filed after the 12 months and within 90 days. Companies with a December year end file their next report, the 10-K, in March, so about half of all November rows were dropped. The window is now 190 days, which is the longest gap between reports that the rule allows anyway.
- **Two petitions found later (12 rows, version 1.1.0).** The petitions of AgileThought, Inc. and CEC Entertainment, Inc. were added to `bankruptcy_events`. The build script labels the months before an added petition with the rule the archive applies to every petition: the petition falls within the 12 months after the month end, the month met the starting conditions, and the source was published within 90 days after those 12 months. This adds the 12 AgileThought months from August 2022 to July 2023 to the `test` split as positive rows. CEC Entertainment adds no rows, because it did not meet inclusion rule 2 after 2013. No existing row changes.

The labels, features and splits of the other 159,964 rows are unchanged. Before applying the updates, the build script checks that its rules reproduce the frozen tables exactly.

## Citation

Credit is not required, but if you use the dataset, please cite it:

```bibtex
@misc{us_bankruptcy_dataset,
  author       = {NathanZane},
  title        = {US Bankruptcy Dataset},
  year         = {2026},
  version      = {1.1.0},
  howpublished = {\url{https://github.com/NathanZane/us-bankruptcy-dataset}}
}
```

## Licence

- Data and documentation: [CC0 1.0](LICENSE-DATA.md) (public domain dedication). You can use them for any purpose without asking.
- Code: [MIT](LICENSE)

The underlying facts come from public SEC filings; see [LICENSE-DATA.md](LICENSE-DATA.md) for what the dedication covers.

## Questions and problems

Please [open an issue](https://github.com/NathanZane/us-bankruptcy-dataset/issues) if you find an error or something unclear. Pull requests are not being accepted at the moment.
