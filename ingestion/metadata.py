import re
import pandas as pd


def clear_brackets_and_nan(value):
    if pd.isna(value):
        return "Unknown"
    return str(value).replace("[", "").replace("]", "").strip() or "Unknown"


def clean_date_iso(value):
    parsed = pd.to_datetime(clear_brackets_and_nan(value), format="mixed", errors="coerce")
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if pd.notna(parsed) else "Unknown"


def enrich_metadata(documents, data_csv_path):
    data = pd.read_csv(data_csv_path).fillna("")
    if data["Filename"].duplicated().any():
        raise ValueError("Metadata CSV contains duplicate filenames")
    lookup = {}
    for row in data.to_dict("records"):
        parties = [re.sub(r"\([^)]*\)", "", p).strip(" []\"'")
                   for p in str(row.get("Parties-Answer", "")).split(";")]
        parties = [p for p in parties if p] + ["Unknown", "Unknown"]
        metadata = {"party_1": parties[0], "party_2": parties[1],
                    "contract_type": clear_brackets_and_nan(row.get("Document Name-Answer", "")),
                    "governing_law": clear_brackets_and_nan(row.get("Governing Law-Answer", "")),
                    "notice_period_to_terminate": clear_brackets_and_nan(row.get("Notice Period To Terminate Renewal- Answer", "")),
                    "renewal_term": clear_brackets_and_nan(row.get("Renewal Term-Answer", ""))}
        for field, column in [("agreement_date", "Agreement Date-Answer"),
                              ("effective_date", "Effective Date-Answer"),
                              ("expiration_date", "Expiration Date-Answer")]:
            metadata[field] = clean_date_iso(row.get(column, ""))
        lookup[row["Filename"].casefold()] = metadata
    for doc in documents:
        doc.metadata.update(lookup.get(doc.metadata["source_file"].casefold(), {}))
    return documents
