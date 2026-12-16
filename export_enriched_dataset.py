import json
import os

import pandas as pd
from sqlalchemy import create_engine, text


def export_from_db(db_path: str, out_xlsx: str = "enriched_dataset.xlsx", analysis_id: int | None = None):
    # DB contains analyses.metrics_json.
    # We'll extract:
    #  CUI, CDI, CCI, PSI, EI, LTMI, TI, NTI, CMI_P
    # plus optionally expertise/participant_idx/metadata.
    #
    # If analysis_id is provided, export only that analysis' participants.

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}")

    engine = create_engine(f"sqlite:///{db_path}")

    query = text("""
        SELECT metrics_json
        FROM analyses
        WHERE metrics_json IS NOT NULL AND metrics_json != ''
    """)

    if analysis_id is not None:
        query = text("""
            SELECT metrics_json
            FROM analyses
            WHERE id = :analysis_id
              AND metrics_json IS NOT NULL
              AND metrics_json != ''
        """)

    with engine.connect() as conn:
        if analysis_id is not None:
            rows = conn.execute(query, {"analysis_id": analysis_id}).fetchall()
        else:
            rows = conn.execute(query).fetchall()

    records = []
    for (metrics_json,) in rows:
        try:
            metrics = json.loads(metrics_json)
        except Exception:
            continue

        participants = metrics.get("participants") or []
        metadata = metrics.get("metadata") or {}
        summary_stats = metrics.get("summary_stats") or {}

        for p in participants:
            # Only keep row8 s that have the required derived values
            rec = {
                "CUI": p.get("CUI"),
                "CDI": p.get("CDI"),
                "CCI": p.get("CCI"),
                "PSI": p.get("PSI"),
                "EI": p.get("EI"),
                "LTMI": p.get("LTMI"),
                "TI": p.get("TI"),
                "NTI": p.get("NTI"),
                "CMI_P": p.get("CMI_P"),
                "participant_idx": p.get("participant_idx"),
                "expertise": p.get("expertise"),
            }

            # If TI/NTI/CMI_P are missing, skip
            if rec["TI"] is None or rec["NTI"] is None or rec["CMI_P"] is None:
                continue

            records.append(rec)

    if not records:
        raise RuntimeError(
            "No participant rows with TI/NTI/CMI_P were found in analyses.metrics_json. "
            "Make sure you've created/saved paper-compliant analyses."
        )

    df = pd.DataFrame(records)

    # Coerce numeric columns
    for col in ["CUI", "CDI", "CCI", "PSI", "EI", "LTMI", "TI", "NTI", "CMI_P"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["CUI", "CDI", "CCI", "PSI", "EI", "LTMI", "TI", "NTI", "CMI_P"])

    # Save
    df.to_excel(out_xlsx, index=False)
    print(f"Exported {len(df)} rows to {out_xlsx}")


if __name__ == "__main__":
    # Default paths matching app.py
    db_path = os.path.join(os.path.dirname(__file__), "instance", "cogn_system.db")
    # Export latest analysis by default (so tests match a single sheet size)
    export_from_db(db_path, out_xlsx="enriched_dataset.xlsx", analysis_id=11)


