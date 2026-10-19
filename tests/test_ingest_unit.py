"""Upload checks, path rules and job helpers (no database, no network)."""

import pytest

from config import Settings, load_categories
from src.api.errors import AppError
from src.api.services.ingest import check_upload, resolve_rel_path
from src.api.services.jobs import REPORT_LIST_LIMIT, options_from_params, report_dict
from src.ingestion.pipeline import IngestReport

SETTINGS = Settings(_env_file=None)
REGISTRY = load_categories(SETTINGS.categories_file)


@pytest.mark.parametrize("name, data", [
    ("cv.pdf", b"%PDF-1.7 ..."),
    ("deck.pptx", b"PK\x03\x04rest"),
    ("notes.md", "# Héllo".encode()),
    ("C:\\Users\\me\\page.html", b"<html></html>"),
])
def test_allowed_uploads(name, data):
    assert check_upload(name, data, REGISTRY) == name.replace("\\", "/").split("/")[-1]


@pytest.mark.parametrize("name, data, code, status", [
    ("virus.exe", b"MZ", "unsupported_file_type", 415),
    ("fake.pdf", b"<html>not a pdf</html>", "content_mismatch", 415),
    ("fake.docx", b"%PDF-1.4", "content_mismatch", 415),
    ("binary.md", b"abc\x00def", "content_mismatch", 415),
    ("empty.pdf", b"", "invalid_file", 422),
    ("~$lock.docx", b"PK\x03\x04", "invalid_file", 422),
    (".hidden.md", b"x", "invalid_file", 422),
])
def test_rejected_uploads(name, data, code, status):
    with pytest.raises(AppError) as err:
        check_upload(name, data, REGISTRY)
    assert (err.value.code, err.value.status_code) == (code, status)


def test_rel_paths_stay_inside_the_data_folder(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert resolve_rel_path("ZX Bank\\Loans.pdf", settings) == ("ZX Bank/Loans.pdf", tmp_path / "ZX Bank" / "Loans.pdf")
    assert resolve_rel_path("  Resumes/./a.pdf ", settings)[0] == "Resumes/a.pdf"
    for bad in ("../secret.txt", "Resumes/../../x", "/etc/passwd", "C:/Windows/win.ini", "", "."):
        with pytest.raises(AppError) as err:
            resolve_rel_path(bad, settings)
        assert err.value.code == "invalid_path", bad


def test_report_dict_keeps_counts_and_trims_lists():
    report = IngestReport(ingested_files=3, tokens=2_000_000, price_per_million=0.02,
                          failed=[(f"f{i}.pdf", "boom") for i in range(REPORT_LIST_LIMIT + 5)])
    data = report_dict(report)
    assert data["failed_count"] == REPORT_LIST_LIMIT + 5 and len(data["failed"]) == REPORT_LIST_LIMIT
    assert data["failed"][0] == ["f0.pdf", "boom"] and data["est_cost_usd"] == 0.04


def test_options_from_params(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    options = options_from_params({"paths": ["Resumes/a.pdf"], "force": True}, settings)
    assert options.paths == [tmp_path / "Resumes/a.pdf"] and options.force and not options.prune
    options = options_from_params({"categories": ["cv"], "prune": True, "refit_sparse": True}, settings)
    assert options.paths is None and options.categories == ["cv"] and options.prune and options.refit_sparse
