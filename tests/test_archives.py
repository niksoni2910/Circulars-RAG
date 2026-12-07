"""Tests for circulars published as zip files."""

import io
import zipfile
from pathlib import Path

from pageindex_rag.ingestion.archives import belongs_to_archive, unpack_pdfs, unpacked_name
from pageindex_rag.catalog import PageIndexCatalog
from pageindex_rag.ingestion.manifest_sync import plan_sync, unpacked_dir
from pageindex_rag.models import CatalogEntry
from pageindex_rag.ingestion.pdf_extractor import make_doc_id

ZIP_NAME = "RuPay - OC039 - FY25-26 - Facility to reset password_3785.zip"


def _zip_bytes(members) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    return buffer.getvalue()


def _oc039_zip(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ZIP_NAME
    path.write_bytes(_zip_bytes([
        ("New folder/", b""),
        ("New folder/OC39 Facility to reset password.pdf", b"%PDF- circular"),
        ("New folder/NFS_RuPay_iRGCS Automated Reset Password  - User Manual V_1.0.pdf", b"%PDF- manual"),
    ]))
    return path


def test_pdfs_in_a_folder_inside_a_zip_are_unpacked(tmp_path: Path):
    archive = _oc039_zip(tmp_path / "downloads")
    pdfs = unpack_pdfs(archive, tmp_path / "unpacked")

    assert sorted(p.name for p in pdfs) == [
        "RuPay - OC039 - FY25-26 - Facility to reset password_3785 - NFS_RuPay_iRGCS Automated Reset Password - User Manual V_1.0.pdf",
        "RuPay - OC039 - FY25-26 - Facility to reset password_3785 - OC39 Facility to reset password.pdf",
    ]
    assert {p.read_bytes() for p in pdfs} == {b"%PDF- circular", b"%PDF- manual"}
    # Unchanged archive: the same files are returned without unpacking again.
    pdfs[0].write_bytes(b"%PDF- kept")
    assert unpack_pdfs(archive, tmp_path / "unpacked") == pdfs
    assert pdfs[0].read_bytes() == b"%PDF- kept"


def test_nested_zips_duplicates_and_unsafe_names(tmp_path: Path):
    inner = _zip_bytes([("Annexure A.pdf", b"%PDF- annexure"), ("readme.txt", b"text")])
    archive = tmp_path / "Insurance Program_667.zip"
    archive.write_bytes(_zip_bytes([
        ("Program.pdf", b"%PDF- program"),
        ("copy/Program.pdf", b"%PDF- program"),  # same content: written once
        ("../../outside.pdf", b"%PDF- outside"),
        ("Annexures - NIA.ZIP", inner),
    ]))
    dest = tmp_path / "unpacked"
    pdfs = unpack_pdfs(archive, dest)

    assert sorted(p.name for p in pdfs) == [
        "Insurance Program_667 - Annexure A.pdf",
        "Insurance Program_667 - Program.pdf",
        "Insurance Program_667 - outside.pdf",
    ]
    assert all(dest in p.parents for p in pdfs)
    assert not (tmp_path / "outside.pdf").exists()
    assert unpacked_name(archive, r"a\b\c?.pdf") == "Insurance Program_667 - c.pdf"


def test_a_long_download_name_is_shortened_but_keeps_its_manifest_id(tmp_path: Path):
    archive = tmp_path / ("23-May-2019 - NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Program "
                          "FY 2019-20 - RuPay Non Premium Cards_667.zip")
    name = unpacked_name(archive, "Annexure A - Claims Process 2019-20 - NIA.pdf")

    assert name == ("23-May-2019 - NPCI - 2019-20 - RuPay - 003 - RuPay Insurance Prog~_667"
                    " - Annexure A - Claims Process 2019-20 - NIA.pdf")
    assert belongs_to_archive(name, archive)


def _manifest(tmp_path: Path, rows) -> Path:
    manifest = tmp_path / "circulars" / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = ["id,product,status,year,year_label,title,file,url,downloaded_at"]
    lines += [f"{i},rupay,{status},2025,{label},t,{path},u,d" for i, status, label, path in rows]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def test_sync_indexes_each_pdf_of_a_zip_download(tmp_path: Path):
    archive = _oc039_zip(tmp_path / "circulars" / "rupay" / "current")
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    # An earlier run made an empty entry for the zip itself.
    empty = CatalogEntry(doc_id=make_doc_id(archive), filename=archive.name, product="rupay")
    catalog.save_catalog([empty])
    manifest = _manifest(tmp_path, [("3785", "current", "FY25-26 ", archive.relative_to(tmp_path))])

    plan = plan_sync(catalog, manifest)

    assert len(plan.tasks) == 2
    assert all(t.action == "build" and t.record_id == "3785" for t in plan.tasks)
    assert all(t.pdf.parent.parent == unpacked_dir(catalog) for t in plan.tasks)
    assert all(t.old_doc_ids == [empty.doc_id] for t in plan.tasks)
    assert all(t.year_label == "FY25-26" for t in plan.tasks)
    assert plan.unmatched == [] and plan.empty_archives == []


def test_sync_removes_a_withdrawn_zip_without_unpacking_it(tmp_path: Path):
    archive = _oc039_zip(tmp_path / "circulars" / "rupay" / "withdrawn")
    catalog = PageIndexCatalog(tmp_path / "pageindex")
    earlier = CatalogEntry(doc_id="earlier", product="rupay",
                           filename=unpacked_name(archive, "OC39 Facility to reset password.pdf"))
    catalog.save_catalog([earlier])
    manifest = _manifest(tmp_path, [("3785", "withdrawn", "FY 25-26", archive.relative_to(tmp_path))])

    plan = plan_sync(catalog, manifest)

    assert [e.doc_id for e in plan.withdrawn] == ["earlier"]
    assert plan.tasks == []
    assert not unpacked_dir(catalog).exists()


def test_a_zip_with_no_pdf_is_reported(tmp_path: Path):
    folder = tmp_path / "circulars" / "rupay" / "current"
    folder.mkdir(parents=True)
    archive = folder / "Notes_9.zip"
    archive.write_bytes(_zip_bytes([("notes.txt", b"text")]))
    plan = plan_sync(PageIndexCatalog(tmp_path / "pageindex"),
                     _manifest(tmp_path, [("9", "current", "FY 25-26", archive.relative_to(tmp_path))]))

    assert plan.tasks == [] and plan.empty_archives == [archive]
