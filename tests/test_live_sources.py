from __future__ import annotations

from io import BytesIO

import pandas as pd

from macrocurve.data.fomc import (
    build_official_policy_events,
    parse_current_calendar,
    parse_historical_year,
    parse_meeting_heading,
)
from macrocurve.data.rtdsm import RTDSMSeries, parse_rtdsm_workbook


def test_fomc_heading_parser_handles_cross_month_conventions() -> None:
    assert parse_meeting_heading("Jan/Feb 31-1 Meeting - 2017", 2017) == (
        pd.Timestamp("2017-01-31"),
        pd.Timestamp("2017-02-01"),
    )
    assert parse_meeting_heading("January 31-February 1 Meeting - 1995", 1995) == (
        pd.Timestamp("1995-01-31"),
        pd.Timestamp("1995-02-01"),
    )


def test_historical_parser_keeps_rate_action_conference_and_drops_closed_meeting() -> None:
    html = """
    <div class="panel panel-default">
      <h5>January 30-31 Meeting - 2001</h5>
      <p>Bluebook</p><a href="/fomc/20010131default.htm">Statement</a>
    </div>
    <div class="panel panel-default">
      <h5>April 18 Conference Call - 2001</h5>
      <a href="/boarddocs/press/general/2001/20010418/">Statement</a>
    </div>
    <div class="panel panel-default">
      <h5>September 15 Meeting - 2001</h5><p>Agenda only</p>
    </div>
    """
    records = parse_historical_year(html, 2001)
    assert [record["decision_date"] for record in records] == [
        pd.Timestamp("2001-01-31"),
        pd.Timestamp("2001-04-18"),
    ]
    assert records[1]["event_kind"] == "conference_statement"


def test_current_calendar_uses_statement_dates() -> None:
    html = """
      <a href="/newsevents/pressreleases/monetary20240131a.htm">HTML</a>
      <a href="/newsevents/pressreleases/monetary20240320a.htm">HTML</a>
      <a href="/newsevents/pressreleases/monetary20250129a.htm">HTML</a>
    """
    records = parse_current_calendar(html, 2024, 2024)
    assert [record["decision_date"] for record in records] == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-03-20"),
    ]


def test_policy_builder_reads_post_decision_range_and_filters_nonaction_calls() -> None:
    dates = pd.date_range("2020-03-01", "2020-03-20", freq="D")
    rates = pd.DataFrame(
        {
            "observation_date": dates,
            "DFEDTARL": [1.0 if day < pd.Timestamp("2020-03-16") else 0.0 for day in dates],
            "DFEDTARU": [1.25 if day < pd.Timestamp("2020-03-16") else 0.25 for day in dates],
            "DFEDTAR": float("nan"),
            "DFF": 1.1,
        }
    )
    meetings = [
        {
            "meeting_start_date": pd.Timestamp("2020-03-15"),
            "meeting_end_date": pd.Timestamp("2020-03-15"),
            "decision_date": pd.Timestamp("2020-03-15"),
            "source_document_id": "official-cut",
            "event_kind": "meeting",
        },
        {
            "meeting_start_date": pd.Timestamp("2020-03-19"),
            "meeting_end_date": pd.Timestamp("2020-03-19"),
            "decision_date": pd.Timestamp("2020-03-19"),
            "source_document_id": "official-call",
            "event_kind": "conference_statement",
        },
    ]
    events = build_official_policy_events(meetings, rates)
    assert len(events) == 1
    assert events["action_class"].item() == "cut"
    assert events["action_bps"].item() == -100.0


def test_rtdsm_parser_retains_vintage_identity_and_required_history() -> None:
    wide = pd.DataFrame(
        {
            "DATE": ["2023:01", "2023:02", "2023:03"],
            "TEST23M3": [100.0, 101.0, 102.0],
        }
    )
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        wide.to_excel(writer, index=False)
    spec = RTDSMSeries("TEST", "test.xlsx", "TEST", "index", "monthly", 2)
    parsed = parse_rtdsm_workbook(
        output.getvalue(),
        spec,
        start_vintage="2023-01-01",
        end_vintage="2023-12-31",
        retrieved_at=pd.Timestamp("2024-01-01", tz="UTC"),
    )
    assert parsed["reference_period"].tolist() == [
        pd.Timestamp("2023-02-01"),
        pd.Timestamp("2023-03-01"),
    ]
    assert parsed["vintage_date"].eq(pd.Timestamp("2023-03-15")).all()
    assert parsed["release_timestamp"].dt.tz is not None
