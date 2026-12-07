from pageindex_rag.models import CatalogEntry
from pageindex_rag.retriever import add_series_years, is_comparison, oldest_first_within_chains


def _page(doc_id, page, text):
    return {"doc_id": doc_id, "page_number": page, "text": text, "circular_number": f"NPCI/UPI/OC {doc_id}/2022-23",
            "filename": f"{doc_id}.pdf", "date": "1 May 2022"}


def _entry(doc_id, year, number, **links):
    return CatalogEntry(doc_id=doc_id, filename=f"{doc_id}.pdf", financial_year=year, circular_number=number, **links)


def test_comparison_questions_are_recognised():
    assert is_comparison("How has the UPI limit changed since 2022?")
    assert is_comparison("Compare the 2023-24 and 2024-25 claim process")
    assert not is_comparison("What is the exchange rate rule for international UPI?")
    assert not is_comparison("From what date is the change effective?")


def test_other_years_are_added_and_chains_read_oldest_first():
    entries = {
        "new": _entry("new", "2024-25", "OC 94A", series_doc_ids=["old"]),
        "old": _entry("old", "2022-23", "OC 94", series_doc_ids=["new"]),
        "other": _entry("other", "2020-21", "OC 5"),
    }
    assert add_series_years(["new", "other"], entries, 3) == (["new", "old", "other"], {"old": "new"})
    pages = [_page("new", 1, ""), _page("other", 1, ""), _page("old", 1, "")]
    assert [p["doc_id"] for p in oldest_first_within_chains(pages, entries)] == ["old", "new", "other"]
