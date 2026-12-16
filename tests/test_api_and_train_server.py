"""End-to-end API tests & hardened TrainingServer security/concurrency tests."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from hotline_nlp.api.app import create_app
from hotline_nlp.config import AppConfig, TrainingConfig, load_config
from hotline_nlp.training.train_server import create_train_app


def test_inference_api_endpoints_and_metrics() -> None:
    cfg = load_config("configs/default.yaml")
    cfg.inference.backend = "mock"
    app = create_app(cfg)

    with TestClient(app) as client:
        # Health check
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Intent classify (queued mode)
        r_cls = client.post(
            "/classify",
            json={
                "text": "帮我查一下快递物流到哪了",
                "model_type": "biz",
                "return_probabilities": True,
                "use_queue": True,
            },
        )
        assert r_cls.status_code == 200
        body = r_cls.json()
        assert body["label"] == "查询物流轨迹"
        assert "is_unknown" in body
        assert "raw_label" in body
        assert "top2_label" in body
        assert body["probabilities"] is not None

        # Intent classify_batch
        r_batch = client.post(
            "/classify_batch",
            json={
                "texts": ["帮我查一下物流", "我要转人工客服"],
                "model_type": "biz",
            },
        )
        assert r_batch.status_code == 200
        results = r_batch.json()["results"]
        assert len(results) == 2
        assert results[1]["label"] == "转人工"
        assert results[1]["rule_applied"] == "human_fallback_keyword"

        # Slot extract & extract_dynamic
        r_slot = client.post("/extract", json={"text": "手机号13812345678单号SF123456789012"})
        assert r_slot.status_code == 200
        types = {e["type"] for e in r_slot.json()["entities"]}
        assert types == {"手机号码", "单号"}

        r_dyn = client.post(
            "/extract_dynamic",
            json={"text": "手机号13812345678单号SF123456789012", "slot_types": ["单号"]},
        )
        assert r_dyn.status_code == 200
        assert [e["type"] for e in r_dyn.json()["entities"]] == ["单号"]

        # Prometheus metrics
        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "hotline_nlp_intent_requests_total" in r_metrics.text


def test_train_server_security_whitelist_and_gpu_lock(tmp_path: Path, monkeypatch) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    ok_script = scripts_dir / "ok_train.py"
    ok_script.write_text("import time; time.sleep(0.2); print('done')\n", encoding="utf-8")

    monkeypatch.setenv("HOTLINE_NLP_TRAIN_API_KEY", "super-secret-test-key")
    cfg = AppConfig(
        training=TrainingConfig(
            allowed_scripts=["ok_train.py"],
            scripts_dir=str(scripts_dir),
            log_dir=str(tmp_path / "logs"),
            max_concurrent_jobs=1,
        )
    )
    app = create_train_app(cfg)
    client = TestClient(app)

    # 1. Missing/wrong API key -> 401
    assert client.post("/train/start", json={"script": "ok_train.py"}).status_code == 401
    assert (
        client.post(
            "/train/start",
            json={"script": "ok_train.py"},
            headers={"X-API-Key": "wrong"},
        ).status_code
        == 401
    )

    headers = {"X-API-Key": "super-secret-test-key"}

    # 2. Path traversal & non-whitelisted script -> 403
    assert client.post("/train/start", json={"script": "../evil.py"}, headers=headers).status_code == 403
    assert client.post("/train/start", json={"script": "not_allowed.py"}, headers=headers).status_code == 403

    # 3. Start valid job & verify GPU concurrency lock rejects second concurrent job (429)
    r1 = client.post("/train/start", json={"script": "ok_train.py"}, headers=headers)
    assert r1.status_code == 200
    job_id = r1.json()["job_id"]

    r2 = client.post("/train/start", json={"script": "ok_train.py"}, headers=headers)
    assert r2.status_code == 429

    # 4. Wait for reaper to finish and verify status & log file
    for _ in range(30):
        st = client.get(f"/train/jobs/{job_id}", headers=headers).json()
        if st["status"] != "running":
            break
        time.sleep(0.05)

    assert st["status"] == "succeeded"
    assert st["return_code"] == 0
    assert "done" in Path(st["log_path"]).read_text(encoding="utf-8")
