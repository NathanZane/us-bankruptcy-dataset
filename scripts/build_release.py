"""Build the public core tables from the audited working package.

Inputs (not part of this repository):
  --package      extracted audit package (the "full audit archive" release asset)
  --submissions  SEC bulk submissions.zip (https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip)

  --updates      the two documented updates to the audit package (default: the folder
                 "updates" next to the package folder, as in the audit archive):
                 eligibility_changes.parquet (months whose eligibility changes after
                 reading more 10-K cover pages) and endpoint_overlay.parquet (negative
                 labels confirmed by a periodic report within 190 instead of 90 days)
  --event-additions  bankruptcy petitions found after the audit package was frozen
                 (default: scripts/event_additions.csv in this repository)

Outputs: data/company_months, data/companies, data/bankruptcy_events (Parquet and
CSV), data/summary.json, data/SHA256SUMS, docs/data_dictionary.csv and
docs/coverage_by_month.csv.

The script first checks that its own admission rules reproduce the audit package's
train, validation, test and final-refit tables exactly, and only then applies the
updates.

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
    "negative_equity": ("negative_parent_equity_flag", "int", "1 if stockholders' equity attributable to the parent (XBRL: StockholdersEquity) is negative, else 0. Missing when the item is not reported."),
    "net_income_to_assets": ("annual_net_income_parent_to_assets", "float", "Annual net income attributable to the parent (XBRL: NetIncomeLoss) / closing total assets of the same annual report."),
    "operating_margin": ("annual_operating_margin", "float", "Annual operating income (XBRL: OperatingIncomeLoss) / annual revenue, latest annual report."),
    "operating_cash_flow_to_assets": ("annual_operating_cfo_to_assets", "float", "Annual net cash from operating activities (XBRL: NetCashProvidedByUsedInOperatingActivities) / closing total assets of the same annual report."),
    "net_loss": ("annual_loss_flag_parent_income", "int", "1 if annual net income attributable to the parent (XBRL: NetIncomeLoss) is negative, else 0. Missing when the item is not reported."),
    "capex_to_assets": ("annual_ppe_capex_payments_to_assets", "float", "Annual payments to acquire property, plant and equipment (XBRL: PaymentsToAcquirePropertyPlantAndEquipment) / closing total assets of the same annual report."),
    "revenue_usd": ("annual_revenue_usd", "float", "Annual revenue in USD, latest annual report (XBRL: Revenues, SalesRevenueNet or RevenueFromContractWithCustomer..., chosen by a fixed rule)."),
    "interest_expense_usd": ("annual_interest_expense_usd", "float", "Annual gross interest expense in USD, latest annual report (XBRL: InterestExpense). Often not reported separately."),
}
LABEL_SRC = "no_floor_analysis_label"
VIEWS = {"development_train": "train", "validation": "validation", "test": "test"}

COMPANY_MONTHS_DOC = [
    ("cik", "string", "SEC Central Index Key, 10 digits with leading zeros. Joins to companies.cik."),
    ("month_end", "date", "Observation date (calendar month end). Features use only filings publicly available by this date."),
    ("split", "string", "train (2010-01 to 2017-09), validation (2019-01 to 2020-09), test (2022-01 to 2025-06) or refit_only (2017-10 to 2018-12, plus a few train-period rows whose label was confirmed only after the training cut-off of 2018-12-31). The gaps are deliberate buffers so that labels of one split are known before the next begins. Not a feature."),
    ("in_final_refit", "bool", "True for rows usable to refit a chosen model on all pre-test data: months up to 2020-09 whose label was known by 2021-12-31. Overlaps train and validation; never add it to them. Not a feature."),
    ("bankrupt_within_12m", "int", "Label. 1 if the company itself filed a bankruptcy petition (Chapter 7, 11 or 15) within the 12 calendar months after month_end, else 0. A petition by a subsidiary alone does not count."),
    *[(k, v[1], v[2]) for k, v in FEATURES.items()],
    ("balance_sheet_accession", "string", "SEC accession number of the filing that supplied the balance-sheet features."),
    ("balance_sheet_form", "string", "Form type of that filing (10-K, 10-Q, ...)."),
    ("balance_sheet_period_end", "date", "Balance sheet date of that filing."),
    ("balance_sheet_available_date", "date", "First date that filing is treated as public."),
    ("annual_accession", "string", "SEC accession number of the annual report that supplied the annual features."),
    ("annual_period_end", "date", "Fiscal year end of that annual report."),
    ("annual_available_date", "date", "First date that annual report is treated as public."),
    ("bankruptcy_event_id", "string", "For label = 1: the event(s) in bankruptcy_events that make the row positive, separated by ';'. Outcome information: never use as a feature."),
    ("first_seen_in_test", "bool", "Test rows only: True if the company has no row in the final-refit data. Not a feature."),
]
COMPANIES_DOC = [
    ("cik", "string", "SEC Central Index Key, 10 digits."),
    ("company_name", "string", "Company name in the SEC submissions snapshot (October 2026). This is the latest name of the SEC registrant number, not the name at each month_end; after a reorganisation or a reuse of the number it can differ from the name used in the panel years. See former_names."),
    ("former_names", "string", "Earlier names recorded by the SEC, separated by ';'."),
    ("sic", "string", "Standard Industrial Classification code in the SEC snapshot (latest, not point-in-time)."),
    ("sic_description", "string", "SEC description of the SIC code."),
    ("state_of_incorporation", "string", "State or country code of incorporation in the SEC snapshot."),
    ("fiscal_year_end", "string", "Fiscal year end as MMDD."),
    ("tickers", "string", "Ticker symbols in the SEC snapshot (October 2026), separated by ';'. Empty for most companies that have since been delisted, including most that went bankrupt: outcome-related, never use as a feature."),
    ("exchanges", "string", "Distinct exchanges in the SEC snapshot (October 2026), separated by ';'. Outcome-related in the same way as tickers."),
    ("first_month", "date", "First month_end of the company in company_months."),
    ("last_month", "date", "Last month_end of the company in company_months. Outcome-related (a company leaves the panel when it goes bankrupt): never use as a feature."),
    ("n_months", "int", "Number of rows in company_months. Outcome-related: never use as a feature."),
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
    ("source_filing_date", "date", "Filing date of the SEC document used as evidence. Where the review did not record it, the filing date of the first supporting accession."),
    ("source_url", "string", "URL of the document used as evidence, almost always on sec.gov. Where the review did not record a document URL, the EDGAR index page of the first supporting accession."),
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


CANDIDATE_COLS = ["cik", "cutoff_date", "financial_core_usable", "elig_source_indicated_no_floor_eligible", "outcome_native_core_label",
                  "outcome_label_information_date_proxy", "outcome_required_original_clock_unknown", "outcome_horizon_end", "outcome_negative_blocker_mask",
                  "outcome_core_event_ids", "calendar_partition", "split_label_information_deadline", "feature_stock_filing_key", "feature_annual_filing_key",
                  LABEL_SRC, "evaluation_usable", "final_refit_eligible",
                  "outcome_origin_blocker_mask", "outcome_at_risk_for_issuer_petition", "outcome_common_maturity_date"]


def read_event_additions(path):
    """Petitions added after the audit package was frozen, in the column layout of bankruptcy_events."""
    add = pd.read_csv(path, dtype="string", keep_default_na=True)
    assert list(add.columns) == [c for c, _, _ in EVENTS_DOC][:-2], "event_additions.csv must have the columns of bankruptcy_events without the last two"
    assert add["event_id"].is_unique and add["chapter"].isin(["7", "11", "15"]).all()
    for col in ("event_date_earliest", "event_date_latest", "source_filing_date"):
        assert add[col].notna().all(), col
    return add


def apply_event_additions(c, label, info, added, source_cutoff):
    """Third update: label the months before a petition that the audit package did not have.

    The rule is the one the audit package applies to every petition (benchmark_policy.assess): a month is positive when
    the petition lies after the month end and within its 12-month horizon, the month could be assessed at all (no
    blocker on the starting conditions, company at risk, clocks known), and the source was published no later than
    90 days after the horizon. The label counts as known from that date. Months at or after the petition get no label,
    as for every other bankruptcy. A month that already carries a label is never changed.
    """
    cutoff, horizon, maturity = (pd.to_datetime(c[k]) for k in ("cutoff_date", "outcome_horizon_end", "outcome_common_maturity_date"))
    event_ids = c["outcome_core_event_ids"].copy()
    changed = pd.Series(False, index=c.index)
    for e in added.itertuples():
        lower, upper, published = pd.Timestamp(e.event_date_earliest), pd.Timestamp(e.event_date_latest), pd.Timestamp(e.source_filing_date)
        assert published <= pd.Timestamp(source_cutoff), e.event_id
        own = c["cik"] == e.cik
        in_horizon = own & (cutoff < lower) & (upper <= horizon)
        overlap = own & (lower <= horizon) & (upper > cutoff)   # the possible petition dates touch the month's horizon
        assert not (overlap & label.notna()).any(), f"{e.event_id}: a month whose horizon contains the petition already has a label"
        assert not (own & (cutoff >= lower) & label.notna()).any(), f"{e.event_id}: a month at or after the petition has a label"
        ok = (in_horizon & (c["outcome_origin_blocker_mask"] == 0) & (c["outcome_at_risk_for_issuer_petition"] == 1)
              & (c["outcome_required_original_clock_unknown"] == 0) & (published <= maturity))
        label = label.where(~ok, 1)
        info = info.where(~ok, maturity.where(maturity >= published, published).dt.strftime("%Y-%m-%d"))
        event_ids = event_ids.where(~ok, json.dumps([e.event_id]))
        changed |= ok
    return label, info, event_ids, changed


def derive(c, eligible, label, info, test_low, final_freeze):
    """The admission rules of the audit package (build_benchmark.py), applied to candidate months with usable core financials."""
    lab = label.where((eligible == 1) & label.isin([0, 1]))
    info, deadline = pd.to_datetime(info), pd.to_datetime(c["split_label_information_deadline"])
    known = lab.notna() & (c["outcome_required_original_clock_unknown"] == 0) & info.notna()
    in_split = known & (info <= deadline)  # no deadline outside train/validation/test months
    in_refit = known & (c["cutoff_date"] < test_low) & (c["outcome_horizon_end"] < test_low) & (info <= pd.Timestamp(final_freeze))
    return lab, in_split, in_refit


def build_company_months(pkg, upd, added):
    contract = json.loads((pkg / "benchmark-contract.json").read_text(encoding="utf-8"))
    test_low = contract["evaluation"]["test_origins"][0]
    final_freeze = contract["evaluation"]["validation_label_cutoff_and_final_fit_freeze"]
    source_cutoff = contract["calendar"]["source_publication_cutoff"]
    changes = pd.read_parquet(upd / "eligibility_changes.parquet")
    endpoint = pd.read_parquet(upd / "endpoint_overlay.parquet")
    changed = pd.MultiIndex.from_frame(changes[["cik", "cutoff_date"]])

    model_cols = [f"model_{orig}" for orig, _, _ in FEATURES.values()]
    parts = []
    for f in sorted((pkg / "data" / "candidate_months").glob("year=*/*.parquet")):  # one file at a time keeps memory low
        t = pq.read_table(f, columns=CANDIDATE_COLS + model_cols, use_threads=False).to_pandas()
        t = t[t["financial_core_usable"] == 1]
        parts.append(t[(t["elig_source_indicated_no_floor_eligible"] == 1) | pd.MultiIndex.from_frame(t[["cik", "cutoff_date"]]).isin(changed)])
    c = pd.concat(parts, ignore_index=True)
    assert not c.duplicated(["cik", "cutoff_date"]).any()
    keys = ["cik", "cutoff_date"]

    # 1. The rules above reproduce the audit package exactly when nothing is updated.
    lab, in_split, in_refit = derive(c, c["elig_source_indicated_no_floor_eligible"], c["outcome_native_core_label"], c["outcome_label_information_date_proxy"], test_low, final_freeze)
    assert lab.fillna(-1).equals(c[LABEL_SRC].fillna(-1)) and (in_split == (c["evaluation_usable"] == 1)).all() and (in_refit == (c["final_refit_eligible"] == 1)).all()
    for src in [*VIEWS, "final_refit"]:
        view = pq.read_table(pkg / "data" / "model" / f"{src}.parquet").to_pandas()
        mine = c[in_refit] if src == "final_refit" else c[in_split & (c["calendar_partition"] == VIEWS[src])]
        both = view.merge(mine, on=keys, suffixes=("", "_c"), validate="one_to_one")
        assert len(both) == len(view) == len(mine), src
        assert (both[LABEL_SRC] == both[f"{LABEL_SRC}_c"]).all(), src
        for orig, _, _ in FEATURES.values():
            a, b = pd.to_numeric(both[orig]), pd.to_numeric(both[f"model_{orig}"])
            assert ((a == b) | (a.isna() & b.isna())).all(), (src, orig)
    before = set(zip(c.loc[in_split | in_refit, "cik"], c.loc[in_split | in_refit, "cutoff_date"]))

    # 2. Apply the two documented updates (see the README section "Updates to the audit package").
    c = c.merge(changes[keys + ["eligible_after"]], on=keys, how="left", validate="one_to_one", indicator="_chg")
    eligible = c["eligible_after"].astype("float64").where(c["_chg"] == "both", c["elig_source_indicated_no_floor_eligible"])
    c = c.merge(endpoint[keys + ["new_label_information_date"]], on=keys, how="left", validate="one_to_one")
    late = c["new_label_information_date"].notna() & c["outcome_native_core_label"].isna() & (c["new_label_information_date"] <= source_cutoff)
    assert (c.loc[late, "outcome_negative_blocker_mask"] == 4).all() and (c.loc[late, "outcome_required_original_clock_unknown"] == 0).all()
    label = c["outcome_native_core_label"].where(~late, 0)
    info = c["outcome_label_information_date_proxy"].where(~late, c["new_label_information_date"])
    lab2, in_split2, in_refit2 = derive(c, eligible, label, info, test_low, final_freeze)
    two_updates = int((in_split2 | in_refit2).sum())

    # 3. Petitions found after the audit package was frozen (see the README section "Updates to the audit package").
    label, info, c["outcome_core_event_ids"], by_event = apply_event_additions(c, label, info, added, source_cutoff)
    lab, in_split, in_refit = derive(c, eligible, label, info, test_low, final_freeze)
    assert ((in_split | in_refit) | ~(in_split2 | in_refit2)).all() and lab[~by_event].fillna(-1).equals(lab2[~by_event].fillna(-1))  # rows are only added
    c[LABEL_SRC] = lab
    c["split"] = c["calendar_partition"].where(in_split, "refit_only")
    c["in_final_refit"] = in_refit
    df = c[in_split | in_refit].copy()
    assert set(df["split"]) <= {"train", "validation", "test", "refit_only"}
    after = set(zip(df["cik"], df["cutoff_date"]))
    new_elig = (c["_chg"] == "both") & (c["eligible_after"] == 1)
    stats = {"rows_before_updates": len(before), "rows_after_updates": len(after), "rows_removed": len(before - after),
             "rows_added": len(after - before),
             "rows_added_by_new_cover_pages": int((new_elig & (in_split | in_refit)).sum()),
             "rows_added_by_longer_confirmation_window_only": int((late & ~new_elig & (in_split | in_refit)).sum()),
             "rows_after_first_two_updates": two_updates,
             "rows_added_by_added_petitions": int((by_event & (in_split | in_refit)).sum()),
             "petitions_added": len(added)}
    refit_ciks = set(df.loc[df["in_final_refit"], "cik"])
    df["unseen_CIK_at_final_refit"] = (~df["cik"].isin(refit_ciks)).astype(int)
    df = df.rename(columns={f"model_{orig}": orig for orig, _, _ in FEATURES.values()})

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
    for col in ("balance_sheet_accession", "balance_sheet_form"):
        out[col] = df[col].astype("string")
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
    return out, stats


def build_events(pkg, cm, added):
    er = pq.read_table(pkg / "data" / "events" / "event_registry.parquet").to_pandas()
    used = set(x for v in cm["bankruptcy_event_id"].dropna() for x in v.split(";"))
    assert not set(added["event_id"]) & set(er["event_id"])
    assert used <= set(er["event_id"]) | set(added["event_id"]), sorted(used - set(er["event_id"]))[:5]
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
    # Fill missing links and filing dates from the first supporting accession.
    first_acc = out["source_accessions"].str.split(";").str[0]
    fm = pq.read_table(pkg / "data" / "provenance" / "filing_metadata.parquet", columns=["accession", "filing_date"]).to_pandas().drop_duplicates("accession").set_index("accession")["filing_date"]
    index_url = "https://www.sec.gov/Archives/edgar/data/" + out["cik"].str.lstrip("0") + "/" + first_acc.str.replace("-", "") + "/" + first_acc + "-index.htm"
    out["source_url"] = out["source_url"].fillna(index_url.where(first_acc.notna())).astype("string")
    filed = pd.Series(to_date(first_acc.map(fm)), index=out.index)
    out["source_filing_date"] = out["source_filing_date"].where(out["source_filing_date"].notna(), filed)
    # The petitions added after the audit package was frozen.
    extra = pd.DataFrame({k: added[k] for k in out.columns[:-2]})
    for col in ("event_date", "event_date_earliest", "event_date_latest", "source_filing_date"):
        extra[col] = to_date(extra[col])
    extra["used_in_labels"] = extra["event_id"].isin(used)
    extra["company_in_company_months"] = extra["cik"].isin(ciks)
    out = pd.concat([out, extra.astype(out.dtypes.to_dict())], ignore_index=True)
    out = out.sort_values(["event_date", "cik", "event_id"]).reset_index(drop=True)
    assert list(out.columns) == [c for c, _, _ in EVENTS_DOC]
    return out


def build_companies(sub_zip, cm):
    g = cm.groupby("cik").agg(first_month=("month_end", "min"), last_month=("month_end", "max"), n_months=("month_end", "size")).reset_index()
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
                "exchanges": ";".join(dict.fromkeys(x for x in (j.get("exchanges") or []) if x)) or None,
            })
    out = pd.DataFrame(rows).astype("string").merge(g, on="cik", validate="one_to_one")
    out["n_months"] = out["n_months"].astype("int32")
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
    ap.add_argument("--updates", type=Path, help="folder with eligibility_changes.parquet and endpoint_overlay.parquet (default: the folder 'updates' next to the package)")
    ap.add_argument("--event-additions", type=Path, default=Path(__file__).resolve().parent / "event_additions.csv", help="petitions found after the audit package was frozen")
    ap.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    a = ap.parse_args()
    data, docs = a.repo / "data", a.repo / "docs"
    data.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)

    added = read_event_additions(a.event_additions)
    cm, stats = build_company_months(a.package, a.updates or a.package.parent / "updates", added)
    ev = build_events(a.package, cm, added)
    co = build_companies(a.submissions, cm)
    write(cm, data / "company_months")
    write(co, data / "companies")
    write(ev, data / "bankruptcy_events")

    cov = cm.groupby("month_end").agg(rows=("cik", "size"), positive_rows=("bankrupt_within_12m", "sum")).reset_index()
    cov.to_csv(docs / "coverage_by_month.csv", index=False, lineterminator="\n")

    rows = [("company_months", *r) for r in COMPANY_MONTHS_DOC] + [("companies", *r) for r in COMPANIES_DOC] + [("bankruptcy_events", *r) for r in EVENTS_DOC]
    dd = pd.DataFrame(rows, columns=["table", "column", "type", "description"])
    orig = {k: v[0] for k, v in FEATURES.items()} | {"month_end": "cutoff_date", "bankrupt_within_12m": LABEL_SRC}
    dd["name_in_audit_archive"] = [orig.get(c) if t == "company_months" else None for t, c in zip(dd["table"], dd["column"])]
    dd.to_csv(docs / "data_dictionary.csv", index=False, lineterminator="\n")

    used = ev[ev["used_in_labels"]]
    main_rows = cm[cm["split"] != "refit_only"]
    summary = {
        "updates_to_audit_package": stats,
        "company_months": {"rows": len(cm), "companies": cm["cik"].nunique(), "first_month": str(cm["month_end"].min()), "last_month": str(cm["month_end"].max()), "positive_rows": int(cm["bankrupt_within_12m"].sum())},
        "train_validation_test": {"rows": len(main_rows), "companies": main_rows["cik"].nunique(), "positive_rows": int(main_rows["bankrupt_within_12m"].sum())},
        "splits": {s: {"rows": len(d), "companies": d["cik"].nunique(), "positive_rows": int(d["bankrupt_within_12m"].sum()), "positive_companies": d.loc[d["bankrupt_within_12m"] == 1, "cik"].nunique(), "first_month": str(d["month_end"].min()), "last_month": str(d["month_end"].max())} for s, d in cm.groupby("split")},
        "final_refit": {"rows": int(cm["in_final_refit"].sum()), "positive_rows": int(cm.loc[cm["in_final_refit"], "bankrupt_within_12m"].sum())},
        "missing_share": {k: round(float(cm[k].isna().mean()), 4) for k in FEATURES},
        "companies": {"rows": len(co), "with_name": int(co["company_name"].notna().sum()), "with_sic": int(co["sic"].notna().sum())},
        "bankruptcy_events": {"rows": len(ev), "used_in_labels": len(used), "episodes_used_in_labels": used["episode_id"].nunique(), "by_chapter": {str(k): int(v) for k, v in ev["chapter"].fillna("not recorded").value_counts().items()},
                              "used_in_labels_by_chapter": {str(k): int(v) for k, v in used["chapter"].fillna("not recorded").value_counts().items()},
                              "of_companies_in_company_months": int(ev["company_in_company_months"].sum()),
                              "without_source_url": int(ev["source_url"].isna().sum()), "used_in_labels_without_source_url": int(used["source_url"].isna().sum())},
        "rows_by_year": {str(y): {"rows": int(len(d)), "companies": int(d["cik"].nunique()), "positive_rows": int(d["bankrupt_within_12m"].sum())} for y, d in cm.groupby(pd.to_datetime(cm["month_end"]).dt.year)},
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
