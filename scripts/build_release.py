"""Build the public core tables from the audited working package.

Inputs (not part of this repository):
  --package      extracted audit package (the "full audit archive" release asset)
  --submissions  SEC bulk submissions.zip (https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip)

Outputs: data/company_months, data/companies, data/bankruptcy_events (Parquet and
CSV), data/summary.json, data/SHA256SUMS and docs/data_dictionary.csv.

Requires pandas and pyarrow.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# public name -> (name in the audit package, type, description)
FEATURES = {
    "log_total_assets": ("ln_assets_usd", "float", "Natural log of total assets in USD (XBRL: Assets), latest balance sheet."),
    "liabilities_to_assets": ("liabilities_to_assets", "float", "Total liabilities / total assets, latest balance sheet (XBRL: Liabilities, Assets)."),
    "cash_to_assets": ("cash_to_assets", "float", "Cash and cash equivalents / total assets, latest balance sheet (XBRL: CashAndCashEquivalentsAtCarryingValue). Excludes restricted cash."),
    "working_capital_to_assets": ("working_capital_to_assets", "float", "(Current assets - current liabilities) / total assets, latest balance sheet (XBRL: AssetsCurrent, LiabilitiesCurrent)."),
    "current_ratio": ("current_ratio", "float", "Current assets / current liabilities, latest balance sheet (XBRL: AssetsCurrent, LiabilitiesCurrent)."),
    "equity_to_assets": ("parent_equity_to_assets", "float", "Stockholders' equity attributable to the parent / total assets, latest balance sheet (XBRL: StockholdersEquity). Excludes noncontrolling interests."),
    "negative_equity": ("negative_parent_equity_flag", "int", "1 if stockholders' equity attributable to the parent (XBRL: StockholdersEquity) is negative, else 0."),
    "net_income_to_assets": ("annual_net_income_parent_to_assets", "float", "Annual net income attributable to the parent (XBRL: NetIncomeLoss) / closing total assets of the same annual report."),
    "operating_margin": ("annual_operating_margin", "float", "Annual operating income (XBRL: OperatingIncomeLoss) / annual revenue, latest annual report."),
    "operating_cash_flow_to_assets": ("annual_operating_cfo_to_assets", "float", "Annual net cash from operating activities (XBRL: NetCashProvidedByUsedInOperatingActivities) / closing total assets of the same annual report."),
    "net_loss": ("annual_loss_flag_parent_income", "int", "1 if annual net income attributable to the parent (XBRL: NetIncomeLoss) is negative, else 0."),
    "capex_to_assets": ("annual_ppe_capex_payments_to_assets", "float", "Annual payments to acquire property, plant and equipment (XBRL: PaymentsToAcquirePropertyPlantAndEquipment) / closing total assets of the same annual report."),
    "revenue_usd": ("annual_revenue_usd", "float", "Annual revenue in USD, latest annual report (XBRL: Revenues, SalesRevenueNet or RevenueFromContractWithCustomer..., chosen by a fixed rule)."),
    "interest_expense_usd": ("annual_interest_expense_usd", "float", "Annual gross interest expense in USD, latest annual report (XBRL: InterestExpense). Often not reported separately."),
}
LABEL_SRC = "no_floor_analysis_label"
VIEWS = {"development_train": "train", "validation": "validation", "test": "test"}

COMPANY_MONTHS_DOC = [
    ("cik", "string", "SEC Central Index Key, 10 digits with leading zeros. Joins to companies.cik."),
    ("month_end", "date", "Observation date (calendar month end). Features use only filings publicly available by this date."),
    ("split", "string", "train (2010-01 to 2017-09), validation (2019-01 to 2020-09), test (2022-01 to 2025-06) or refit_only. The gaps are deliberate buffers so that labels of one split are known before the next begins."),
    ("in_final_refit", "bool", "True for rows usable to refit a chosen model on all pre-test data (through 2021-12). Overlaps train and validation; never add it to them."),
    ("bankrupt_within_12m", "int", "Label. 1 if the company filed a bankruptcy petition (Chapter 7, 11 or 15) within the 12 calendar months after month_end, else 0."),
    *[(k, v[1], v[2]) for k, v in FEATURES.items()],
    ("balance_sheet_accession", "string", "SEC accession number of the filing that supplied the balance-sheet features."),
    ("balance_sheet_form", "string", "Form type of that filing (10-K, 10-Q, ...)."),
    ("balance_sheet_period_end", "date", "Balance sheet date of that filing."),
    ("balance_sheet_available_date", "date", "First date that filing is treated as public."),
    ("annual_accession", "string", "SEC accession number of the annual report that supplied the annual features."),
    ("annual_period_end", "date", "Fiscal year end of that annual report."),
    ("annual_available_date", "date", "First date that annual report is treated as public."),
    ("bankruptcy_event_id", "string", "For label = 1: the event(s) in bankruptcy_events that make the row positive, separated by ';'. Outcome information: never use as a feature."),
    ("first_seen_in_test", "bool", "Test rows only: True if the company has no row in the final-refit data."),
]
COMPANIES_DOC = [
    ("cik", "string", "SEC Central Index Key, 10 digits."),
    ("company_name", "string", "Company name in the SEC submissions snapshot. This is the latest name, not the name at each month_end."),
    ("former_names", "string", "Earlier names recorded by the SEC, separated by ';'."),
    ("sic", "string", "Standard Industrial Classification code in the SEC snapshot (latest, not point-in-time)."),
    ("sic_description", "string", "SEC description of the SIC code."),
    ("state_of_incorporation", "string", "State or country code of incorporation in the SEC snapshot."),
    ("fiscal_year_end", "string", "Fiscal year end as MMDD."),
    ("tickers", "string", "Ticker symbols in the SEC snapshot, separated by ';'. Empty for most delisted companies."),
    ("exchanges", "string", "Exchanges in the SEC snapshot, separated by ';'."),
    ("first_month", "date", "First month_end of the company in company_months."),
    ("last_month", "date", "Last month_end of the company in company_months."),
    ("n_months", "int", "Number of rows in company_months."),
    ("n_positive_months", "int", "Number of rows with bankrupt_within_12m = 1."),
    ("n_bankruptcy_events", "int", "Number of rows for this cik in bankruptcy_events."),
]
EVENTS_DOC = [
    ("event_id", "string", "Event identifier. Referenced by company_months.bankruptcy_event_id."),
    ("episode_id", "string", "Groups events that belong to the same bankruptcy episode."),
    ("cik", "string", "SEC Central Index Key of the company the event is recorded for."),
    ("petitioner_name", "string", "Legal name of the petitioner as reported."),
    ("event_date", "date", "Petition date."),
    ("event_date_earliest", "date", "Earliest supported petition date when the exact day is uncertain."),
    ("event_date_latest", "date", "Latest supported petition date when the exact day is uncertain."),
    ("event_date_precision", "string", "Precision of event_date (day, ...)."),
    ("chapter", "string", "US Bankruptcy Code chapter: 7, 11 or 15."),
    ("court", "string", "Court as reported."),
    ("jurisdiction", "string", "Jurisdiction as reported."),
    ("case_number", "string", "Case number as reported in the source."),
    ("source_filing_date", "date", "Filing date of the SEC document used as evidence."),
    ("source_url", "string", "URL of that document on sec.gov."),
    ("source_accessions", "string", "SEC accession numbers of all supporting documents, separated by ';'."),
    ("used_in_labels", "bool", "True if at least one company_months row is positive because of this event."),
    ("company_in_company_months", "bool", "True if the cik has rows in company_months."),
]


def to_date(s):
    return pd.to_datetime(s, errors="coerce").dt.date


def join_list(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
        return None
    items = json.loads(v) if isinstance(v, str) and v.startswith("[") else v
    return ";".join(str(x) for x in items) if isinstance(items, list) else str(items)


def build_company_months(pkg):
    frames = {}
    for src in [*VIEWS, "final_refit"]:
        frames[src] = pq.read_table(pkg / "data" / "model" / f"{src}.parquet").to_pandas()
    for src, df in frames.items():
        assert not df.duplicated(["cik", "cutoff_date"]).any(), src
        for pub, (orig, _, _) in FEATURES.items():
            assert (df[orig].isna() == (df[f"{orig}__missing"] == 1)).all(), (src, orig)
    main = pd.concat([frames[s].assign(split=VIEWS[s]) for s in VIEWS], ignore_index=True)
    assert not main.duplicated(["cik", "cutoff_date"]).any()
    refit = frames["final_refit"]
    keys = ["cik", "cutoff_date"]
    both = main.merge(refit, on=keys, suffixes=("", "_r"))
    for pub, (orig, _, _) in FEATURES.items():
        a, b = both[orig], both[f"{orig}_r"]
        assert ((a == b) | (a.isna() & b.isna())).all(), orig
    assert (both[LABEL_SRC] == both[f"{LABEL_SRC}_r"]).all()
    only = refit.merge(main[keys], on=keys, how="left", indicator=True)
    only = only[only["_merge"] == "left_only"].drop(columns="_merge").assign(split="refit_only")
    df = pd.concat([main, only], ignore_index=True)
    refit_keys = set(zip(refit["cik"], refit["cutoff_date"]))
    df["in_final_refit"] = [k in refit_keys for k in zip(df["cik"], df["cutoff_date"])]

    cols = ["cik", "cutoff_date", "feature_stock_filing_key", "feature_annual_filing_key", "outcome_core_event_ids", LABEL_SRC]
    wanted = set(df["cik"].unique())
    parts = []
    for f in sorted((pkg / "data" / "candidate_months").glob("year=*/*.parquet")):  # one file at a time keeps memory low
        t = pq.read_table(f, columns=cols, use_threads=False).to_pandas()
        parts.append(t[t["cik"].isin(wanted)])
    cand = pd.concat(parts, ignore_index=True).rename(columns={LABEL_SRC: "label_c"})
    df = df.merge(cand, on=keys, how="left", validate="one_to_one")
    assert df["label_c"].notna().all() and (df["label_c"] == df[LABEL_SRC]).all()

    ff = pq.read_table(pkg / "data" / "provenance" / "financial_filings.parquet", columns=["filing_key", "cik", "accession", "form", "period_end", "available_date"]).to_pandas()
    for side, key in (("balance_sheet", "feature_stock_filing_key"), ("annual", "feature_annual_filing_key")):
        f = ff.rename(columns={"filing_key": key, "cik": f"{side}_cik", "accession": f"{side}_accession", "form": f"{side}_form", "period_end": f"{side}_period_end", "available_date": f"{side}_available_date"})
        df = df.merge(f, on=key, how="left", validate="many_to_one")
        linked = df[f"{side}_accession"].notna()
        assert (df.loc[linked, f"{side}_cik"] == df.loc[linked, "cik"]).all(), side
        assert (pd.to_datetime(df.loc[linked, f"{side}_available_date"]) <= pd.to_datetime(df.loc[linked, "cutoff_date"])).all(), side

    out = pd.DataFrame({"cik": df["cik"].astype("string"), "month_end": to_date(df["cutoff_date"]), "split": df["split"].astype("string"), "in_final_refit": df["in_final_refit"].astype(bool), "bankrupt_within_12m": df[LABEL_SRC].astype("int8")})
    for pub, (orig, kind, _) in FEATURES.items():
        num = pd.to_numeric(df[orig], errors="coerce")
        assert num.isna().equals(df[orig].isna()), orig
        out[pub] = num.astype("Int8") if kind == "int" else num.astype("float64")
    for c in ("balance_sheet_accession", "balance_sheet_form"):
        out[c] = df[c].astype("string")
    out["balance_sheet_period_end"] = to_date(df["balance_sheet_period_end"])
    out["balance_sheet_available_date"] = to_date(df["balance_sheet_available_date"])
    out["annual_accession"] = df["annual_accession"].astype("string")
    out["annual_period_end"] = to_date(df["annual_period_end"])
    out["annual_available_date"] = to_date(df["annual_available_date"])
    ev = df["outcome_core_event_ids"].map(join_list)
    out["bankruptcy_event_id"] = ev.where(df[LABEL_SRC] == 1, None).astype("string")
    out["first_seen_in_test"] = (df["unseen_CIK_at_final_refit"] == 1).where(df["split"] == "test", None).astype("boolean")
    assert out.loc[out["bankrupt_within_12m"] == 1, "bankruptcy_event_id"].notna().all()
    out = out.sort_values(["cik", "month_end"]).reset_index(drop=True)
    assert list(out.columns) == [c for c, _, _ in COMPANY_MONTHS_DOC]
    return out


def build_events(pkg, cm):
    er = pq.read_table(pkg / "data" / "events" / "event_registry.parquet").to_pandas()
    used = set(x for v in cm["bankruptcy_event_id"].dropna() for x in v.split(";"))
    assert used <= set(er["event_id"]), sorted(used - set(er["event_id"]))[:5]
    ciks = set(cm["cik"])
    out = pd.DataFrame({
        "event_id": er["event_id"].astype("string"),
        "episode_id": er["episode_id"].astype("string"),
        "cik": er["cik"].astype("string"),
        "petitioner_name": er["legal_petitioner_name"].astype("string"),
        "event_date": to_date(er["event_date"]),
        "event_date_earliest": to_date(er["event_lower"]),
        "event_date_latest": to_date(er["event_upper"]),
        "event_date_precision": er["event_date_precision"].astype("string"),
        "chapter": er["chapter"].astype("string"),
        "court": er["court"].astype("string"),
        "jurisdiction": er["jurisdiction"].astype("string"),
        "case_number": er["case_number_as_reported"].astype("string"),
        "source_filing_date": to_date(er["filing_date"]),
        "source_url": er["source_event_url"].astype("string"),
        "source_accessions": er["source_accessions_json"].map(join_list).astype("string"),
        "used_in_labels": er["event_id"].isin(used),
        "company_in_company_months": er["cik"].isin(ciks),
    })
    out = out.sort_values(["event_date", "cik", "event_id"]).reset_index(drop=True)
    assert list(out.columns) == [c for c, _, _ in EVENTS_DOC]
    return out


def build_companies(sub_zip, cm, events):
    g = cm.groupby("cik").agg(first_month=("month_end", "min"), last_month=("month_end", "max"), n_months=("month_end", "size"), n_positive_months=("bankrupt_within_12m", "sum")).reset_index()
    nev = events.groupby("cik").size()
    rows = []
    with zipfile.ZipFile(sub_zip) as zf:
        members = set(zf.namelist())
        for cik in g["cik"]:
            name = f"CIK{cik}.json"
            j = json.loads(zf.read(name)) if name in members else {}
            rows.append({
                "cik": cik,
                "company_name": j.get("name") or None,
                "former_names": ";".join(f["name"] for f in j.get("formerNames", []) if f.get("name")) or None,
                "sic": j.get("sic") or None,
                "sic_description": j.get("sicDescription") or None,
                "state_of_incorporation": j.get("stateOfIncorporation") or None,
                "fiscal_year_end": j.get("fiscalYearEnd") or None,
                "tickers": ";".join(j.get("tickers") or []) or None,
                "exchanges": ";".join(x for x in (j.get("exchanges") or []) if x) or None,
            })
    out = pd.DataFrame(rows).astype("string").merge(g, on="cik", validate="one_to_one")
    out["n_months"] = out["n_months"].astype("int32")
    out["n_positive_months"] = out["n_positive_months"].astype("int32")
    out["n_bankruptcy_events"] = out["cik"].map(nev).fillna(0).astype("int32")
    out = out.sort_values("cik").reset_index(drop=True)
    assert list(out.columns) == [c for c, _, _ in COMPANIES_DOC]
    return out


def write(df, base):
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, f"{base}.parquet", compression="zstd")
    df.to_csv(f"{base}.csv.gz" if len(df) > 50000 else f"{base}.csv", index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0} if len(df) > 50000 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    a = ap.parse_args()
    data, docs = a.repo / "data", a.repo / "docs"
    data.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)

    cm = build_company_months(a.package)
    ev = build_events(a.package, cm)
    co = build_companies(a.submissions, cm, ev)
    write(cm, data / "company_months")
    write(co, data / "companies")
    write(ev, data / "bankruptcy_events")

    rows = [("company_months", *r) for r in COMPANY_MONTHS_DOC] + [("companies", *r) for r in COMPANIES_DOC] + [("bankruptcy_events", *r) for r in EVENTS_DOC]
    dd = pd.DataFrame(rows, columns=["table", "column", "type", "description"])
    orig = {k: v[0] for k, v in FEATURES.items()} | {"month_end": "cutoff_date", "bankrupt_within_12m": LABEL_SRC}
    dd["name_in_audit_archive"] = [orig.get(c) if t == "company_months" else None for t, c in zip(dd["table"], dd["column"])]
    dd.to_csv(docs / "data_dictionary.csv", index=False, lineterminator="\n")

    used = ev[ev["used_in_labels"]]
    main_rows = cm[cm["split"] != "refit_only"]
    summary = {
        "company_months": {"rows": len(cm), "companies": cm["cik"].nunique(), "first_month": str(cm["month_end"].min()), "last_month": str(cm["month_end"].max()), "positive_rows": int(cm["bankrupt_within_12m"].sum())},
        "train_validation_test": {"rows": len(main_rows), "companies": main_rows["cik"].nunique(), "positive_rows": int(main_rows["bankrupt_within_12m"].sum())},
        "splits": {s: {"rows": len(d), "companies": d["cik"].nunique(), "positive_rows": int(d["bankrupt_within_12m"].sum()), "positive_companies": d.loc[d["bankrupt_within_12m"] == 1, "cik"].nunique(), "first_month": str(d["month_end"].min()), "last_month": str(d["month_end"].max())} for s, d in cm.groupby("split")},
        "final_refit": {"rows": int(cm["in_final_refit"].sum()), "positive_rows": int(cm.loc[cm["in_final_refit"], "bankrupt_within_12m"].sum())},
        "missing_share": {k: round(float(cm[k].isna().mean()), 4) for k in FEATURES},
        "companies": {"rows": len(co), "with_name": int(co["company_name"].notna().sum()), "with_sic": int(co["sic"].notna().sum())},
        "bankruptcy_events": {"rows": len(ev), "used_in_labels": len(used), "episodes_used_in_labels": used["episode_id"].nunique(), "by_chapter": {str(k): int(v) for k, v in ev["chapter"].fillna("not recorded").value_counts().items()}},
    }
    # write_bytes, not write_text: Windows would otherwise turn "\n" into "\r\n"
    (data / "summary.json").write_bytes((json.dumps(summary, indent=2, default=str) + "\n").encode("utf-8"))
    files = sorted(p for p in data.iterdir() if p.name != "SHA256SUMS")
    (data / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files).encode("utf-8"))
    print(json.dumps(summary, indent=1, default=str))
    for p in files:
        print(f"{p.stat().st_size/2**20:7.2f} MiB  {p.name}")


if __name__ == "__main__":
    main()
