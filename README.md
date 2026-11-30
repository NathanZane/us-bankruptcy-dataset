# US Bankruptcy Dataset

A monthly panel of US public companies with financial ratios and a label that says whether the company filed for bankruptcy in the following 12 months. It is built from SEC EDGAR filings and is meant for credit risk, default prediction and financial distress research.

Each row is one company at one month end. The features use only filings that were public by that date, and every row links back to the SEC filing its numbers came from.

| | |
| --- | --- |
| Rows (company-months) | 159,972 |
| Companies | 3,843 |
| Period | January 2010 to June 2025 |
| Positive rows (bankruptcy within 12 months) | 2,092 (1.3%) |
| Bankruptcy events documented | 929 (Chapter 11: 846, Chapter 7: 73, Chapter 15: 6) |
| Features | 14 financial ratios and amounts |
| Size | about 6 MB (Parquet) |

## Files

| File | Rows | What it is |
| --- | --- | --- |
| [`data/company_months.parquet`](data/company_months.parquet) (also `.csv.gz`) | 159,972 | The main table: features, label, split and source filings |
| [`data/companies.parquet`](data/companies.parquet) (also `.csv`) | 3,843 | One row per company: name, industry (SIC), state, tickers |
| [`data/bankruptcy_events.parquet`](data/bankruptcy_events.parquet) (also `.csv`) | 929 | One row per bankruptcy petition: date, chapter, court, case number, source document |
| [`docs/data_dictionary.csv`](docs/data_dictionary.csv) | | Every column of every table, with type and description |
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
print(train["bankrupt_within_12m"].mean())   # 0.0090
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
accession = row["balance_sheet_accession"]            # e.g. 0001144204-17-045100
url = f"https://www.sec.gov/Archives/edgar/data/{int(row['cik'])}/{accession.replace('-', '')}/{accession}-index.htm"
```

### R

```r
library(arrow)
df <- read_parquet("data/company_months.parquet")
table(df$split, df$bankrupt_within_12m)
```

### DuckDB / SQL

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
| Logistic regression | validation | 0.881 | 0.089 |
| Logistic regression | test | 0.813 | 0.073 |
| Gradient boosting | validation | 0.849 | 0.137 |
| Gradient boosting | test | 0.838 | 0.077 |

A random ranking scores an average precision of about 0.016 on test, the share of positive rows.

## The label

`bankrupt_within_12m` is 1 if the company filed a bankruptcy petition under Chapter 7, 11 or 15 of the US Bankruptcy Code within the 12 calendar months after `month_end`, and 0 otherwise.

- A company that goes bankrupt therefore has up to 12 positive rows, one for each month in the year before the petition. Count companies or events, not rows, when you report how many bankruptcies a model saw.
- Bankruptcies were identified from the companies' own SEC filings (mainly Form 8-K, Item 1.03) and checked against the source document. The supporting document is in `bankruptcy_events.source_url`.
- The label covers bankruptcy petitions only. Other credit events (missed payments, distressed exchanges, delistings) are not labelled.
- A row is included only when its full 12-month follow-up window was observable, so a 0 means "no petition was found", not "unknown".

## Splits

The `split` column gives a ready-made chronological split.

| Split | Months | Rows | Companies | Positive rows | Companies with a bankruptcy |
| --- | --- | --- | --- | --- | --- |
| `train` | 2010-01 to 2017-09 | 65,389 | 1,904 | 589 | 70 |
| `validation` | 2019-01 to 2020-09 | 13,303 | 1,435 | 240 | 37 |
| `test` | 2022-01 to 2025-06 | 74,677 | 2,729 | 1,212 | 136 |
| `refit_only` | 2017-10 to 2018-12 | 6,603 | 1,206 | 51 | 15 |

- The gaps between splits are deliberate. A label looks 12 months ahead, so the months just before a split boundary are held out to stop information leaking across it. This is why late 2020 and 2021 have no rows.
- `in_final_refit` marks the 85,295 rows up to the end of 2021 that can be used to refit a chosen model before scoring the test split. It overlaps `train` and `validation` and adds the `refit_only` rows; do not add it to the other splits when counting.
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
| `equity_to_assets` | Stockholders' equity attributable to the parent / total assets | 29% |
| `negative_equity` | 1 if that equity is negative | 29% |
| `net_income_to_assets` | Annual net income attributable to the parent / total assets | 24% |
| `operating_margin` | Annual operating income / annual revenue | 46% |
| `operating_cash_flow_to_assets` | Annual operating cash flow / total assets | 29% |
| `net_loss` | 1 if annual net income is negative | 23% |
| `capex_to_assets` | Annual capital expenditure / total assets | 44% |
| `revenue_usd` | Annual revenue (USD) | 38% |
| `interest_expense_usd` | Annual interest expense (USD) | 62% |

- A missing value means the company did not report that exact item in a usable form. It never means zero. Missingness itself is informative, so consider adding indicator columns.
- The definitions are deliberately strict: a value is used only when the filing reports the specific XBRL concept, with no substitutes. This is why some features are often missing.
- The ratios are raw and contain extreme values. Clip or transform them, using statistics from the training rows only.
- The XBRL concept behind each feature is given in [`docs/data_dictionary.csv`](docs/data_dictionary.csv).

## Which companies are included

A company-month is included when all of these hold:

1. The company files financial statements with the SEC in XBRL and reports both total assets and total liabilities.
2. Its filings indicate that it has securities listed on a US exchange, is not a shell company and is not classified as a financial company at that time.
3. The 12 months after `month_end` could be followed up for a bankruptcy petition.

Coverage grows over time because the evidence used for rule 2 is richer in recent filings: about 1,000 to 1,400 companies a year up to 2020 and about 2,200 from 2022.

## Limitations

Read these before drawing conclusions.

- **Not a census.** The dataset does not contain every US listed company, and the rules above are applied to what the SEC filings show. Do not use it to estimate the bankruptcy rate of the whole market.
- **Bankruptcies are those found in SEC filings.** A company that stopped filing before it went bankrupt can be missed. The review of each event was AI-assisted, and events were not checked independently against court dockets.
- **Early years are thin.** 2010 has 250 companies and no positive rows; the train split has 70 bankrupt companies.
- **Company details are a snapshot.** `companies` holds the name, SIC code, state and tickers as the SEC listed them in October 2026, not as they were at each `month_end`. Do not use them as point-in-time features.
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

A separate **audit archive** (about 1.4 GB) is attached to each release for anyone who wants to go deeper. It holds the full candidate frame of 4.1 million company-months with the reason each one was included or excluded, the raw financial facts selected from each filing, and metadata for about 2 million filings. The column names in the archive are the original working names; `docs/data_dictionary.csv` maps them to the names used here.

## Citation

Credit is not required, but if you use the dataset, please cite it:

```bibtex
@misc{us_bankruptcy_dataset,
  author       = {NathanZane},
  title        = {US Bankruptcy Dataset},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/NathanZane/us-bankruptcy-dataset}}
}
```

## Licence

- Data and documentation: [CC0 1.0](LICENSE-DATA.md) (public domain dedication). You can use them for any purpose without asking.
- Code: [MIT](LICENSE)

The underlying facts come from public SEC filings; see [LICENSE-DATA.md](LICENSE-DATA.md) for what the dedication covers.

## Questions and problems

Please [open an issue](https://github.com/NathanZane/us-bankruptcy-dataset/issues) if you find an error or something unclear. Pull requests are not being accepted at the moment.
