"""Comprehensive FastAPI REST API endpoint tests (Phase 10)."""

from dataclasses import replace
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.api import genomes as genomes_api
from app.core.config import settings
from app.database import BenchmarkRunRecord
from app.engine.gpu import probe_gpu_backend
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    app = create_app(database_url=db_url, data_dir=tmp_path / "data", num_workers=1)
    return TestClient(app)


def _poll_job_done(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_genome_upload_synthetic_demo_list_get_delete(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. Multipart FASTA upload via POST /genomes
        fasta_bytes = b">chr1\nATATATATATGCTGAATCGTACGTTAGCTAAGGATATATATAT\n"
        up_resp = client.post(
            "/genomes",
            files={"file": ("../../evil/sample.fasta", fasta_bytes, "text/plain")},
            data={"name": "uploaded-sample"},
        )
        assert up_resp.status_code == 201
        g_up = up_resp.json()
        assert g_up["name"] == "uploaded-sample"
        assert g_up["total_length"] == 43
        assert g_up["source_type"] == "fasta"

        # 2. Synthetic JSON via POST /genomes
        syn_resp = client.post(
            "/genomes",
            json={"name": "syn-10k", "total_length": 10000, "num_chromosomes": 2, "seed": 7},
        )
        assert syn_resp.status_code == 201
        g_syn = syn_resp.json()
        assert g_syn["total_length"] == 10000
        assert len(g_syn["sequences"]) == 2

        # 3. Demo genome loader
        demo_resp = client.post("/genomes/demo")
        assert demo_resp.status_code == 201
        g_demo = demo_resp.json()
        assert g_demo["total_length"] == 288
        assert g_demo["n_count"] == 1

        # 4. List & Get
        list_resp = client.get("/genomes")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 3

        get_resp = client.get(f"/genomes/{g_up['genome_id']}")
        assert get_resp.status_code == 200
        assert get_resp.json()["genome_id"] == g_up["genome_id"]

        # 5. Delete
        del_resp = client.delete(f"/genomes/{g_up['genome_id']}")
        assert del_resp.status_code == 200
        assert client.get(f"/genomes/{g_up['genome_id']}").status_code == 404


def test_guides_and_end_to_end_job_workflow_and_equivalence(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        demo_genome = client.post("/genomes/demo").json()
        guides = client.get("/guides").json()["items"]
        assert len(guides) == 2

        # Register an extra guide + batch
        g_new = client.post(
            "/guides",
            json={"name": "extra_g", "sequence": "acgtacgtacgtacgtacgt"},
        )
        assert g_new.status_code == 201
        assert g_new.json()["sequence"] == "ACGTACGTACGTACGTACGT"

        g_batch = client.post(
            "/guides/batch",
            json={
                "guides": [
                    {"name": "b1", "sequence": "AAAAAAAAAAAAAAAAAAAA"},
                    {"name": "b2", "sequence": "CCCCCCCCCCCCCCCCCCCC"},
                ]
            },
        )
        assert g_batch.status_code == 201
        assert g_batch.json()["total"] == 2

        # Run demo guides on both reference and cpu_numpy backends
        guide_ids = [g["guide_id"] for g in guides]
        j_ref = client.post(
            "/jobs",
            json={
                "genome_id": demo_genome["genome_id"],
                "guide_ids": guide_ids,
                "pam": "NGG",
                "max_mismatches": 4,
                "backend": "reference",
            },
        )
        assert j_ref.status_code == 202
        j_cpu = client.post(
            "/jobs",
            json={
                "genome_id": demo_genome["genome_id"],
                "guide_ids": guide_ids,
                "pam": "NGG",
                "max_mismatches": 4,
                "backend": "cpu_numpy",
            },
        )
        assert j_cpu.status_code == 202

        done_ref = _poll_job_done(client, j_ref.json()["job_id"])
        done_cpu = _poll_job_done(client, j_cpu.json()["job_id"])
        assert done_ref["status"] == "COMPLETED"
        assert done_cpu["status"] == "COMPLETED"
        assert done_ref["total_hits"] == done_cpu["total_hits"] >= 7

        # Pagination & filtering on hits
        hits_page = client.get(f"/jobs/{done_cpu['job_id']}/hits?limit=3&offset=0").json()
        assert len(hits_page["items"]) == 3
        assert hits_page["total"] == done_cpu["total_hits"]

        exact_hits = client.get(f"/jobs/{done_cpu['job_id']}/hits?mismatches=0").json()
        assert exact_hits["total"] == 3
        assert all(h["mismatches"] == 0 for h in exact_hits["items"])

        # Summary / histogram
        summary = client.get(f"/jobs/{done_cpu['job_id']}/summary")
        assert summary.status_code == 200
        assert summary.json()["exact_matches"] == 3
        assert "not biologically validated" in summary.json()["disclaimer"].lower()

        # List jobs & 409 cancelling completed job
        assert client.get("/jobs").json()["total"] == 2
        assert client.delete(f"/jobs/{done_cpu['job_id']}").status_code == 409


def test_backends_and_benchmarks_endpoints(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        backends_resp = client.get("/backends")
        assert backends_resp.status_code == 200
        by_id = {b["id"]: b for b in backends_resp.json()["items"]}
        assert by_id["reference"]["available"] is True
        assert by_id["cpu_numpy"]["available"] is True
        assert by_id["gpu_cuda"]["available"] is probe_gpu_backend().available

        # Seed a benchmark record in DB and retrieve via /benchmarks
        client.app.state.container.repo.save_benchmark_run(
            BenchmarkRunRecord(
                run_id="api-bench-1",
                scenario="demo_test",
                backend="cpu_numpy",
                genome_size_bp=1_000_000,
                num_guides=10,
                max_mismatches=4,
                pam="NGG",
                repeats=3,
                median_total_seconds=0.1,
                spread_total_seconds=0.01,
                median_transfer_seconds=0.0,
                median_kernel_seconds=0.09,
                median_decode_seconds=0.01,
                median_throughput_mbps=10.0,
                site_comparisons_per_sec=1_000_000.0,
                hits_found=5,
                matches_reference=True,
            )
        )
        bench_resp = client.get("/benchmarks")
        assert bench_resp.status_code == 200
        assert bench_resp.json()["total"] == 1
        assert bench_resp.json()["items"][0]["run_id"] == "api-bench-1"


def test_api_error_handling_and_validation(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path) as client:
        # Unknown IDs -> 404
        assert client.get("/genomes/unknown").status_code == 404
        assert client.delete("/genomes/unknown").status_code == 404
        assert client.get("/guides/unknown").status_code == 404
        assert client.get("/jobs/unknown").status_code == 404
        assert client.delete("/jobs/unknown").status_code == 404
        assert client.get("/jobs/unknown/hits").status_code == 404

        # Invalid FASTA -> 400
        bad_fasta = client.post(
            "/genomes",
            files={"file": ("bad.fasta", b">chr1\nACGTZ\n", "text/plain")},
        )
        assert bad_fasta.status_code == 400
        assert bad_fasta.json()["code"] == "fasta_parse_error"

        # Oversized FASTA upload -> 413
        monkeypatch.setattr(genomes_api, "settings", replace(settings, max_upload_bytes=30))
        too_big = client.post(
            "/genomes",
            files={"file": ("big.fasta", b">chr1\n" + b"A" * 50, "text/plain")},
        )
        assert too_big.status_code == 413
        assert too_big.json()["code"] == "payload_too_large"

        # Invalid guide & invalid job params -> 422
        assert client.post("/guides", json={"name": "bad", "sequence": "ACGT"}).status_code == 422
        assert client.post("/guides", json={"name": "bad", "sequence": "A" * 19 + "N"}).status_code == 422
        assert client.post(
            "/jobs",
            json={"genome_id": "x", "guide_ids": ["y"], "pam": "BAD!", "max_mismatches": 9},
        ).status_code == 422

        # Unavailable GPU backend -> 400
        if not probe_gpu_backend().available:
            demo = client.post("/genomes/demo").json()
            guides = client.get("/guides").json()["items"]
            gpu_resp = client.post(
                "/jobs",
                json={
                    "genome_id": demo["genome_id"],
                    "guide_ids": [guides[0]["guide_id"]],
                    "backend": "gpu_cuda",
                },
            )
            assert gpu_resp.status_code == 400
            assert gpu_resp.json()["code"] == "backend_unavailable"
