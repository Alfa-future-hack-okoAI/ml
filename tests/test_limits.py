from alfa_ml import pipeline


def test_limits_reask_then_cut(monkeypatch):
    calls = []

    def fake(role, system, user, deadline=None):
        calls.append(user)
        return {"insight": "слово " * 40, "for_you": [{"text": "ок"}]}, {}

    monkeypatch.setattr(pipeline.llm, "ask_json", fake)
    monkeypatch.setattr(pipeline, "prompts", lambda: {"x": {"role": "brief", "system": "s", "user": "u",
                                                          "limits": {"insight": 50, "for_you[].text": 10}}})
    out, _ = pipeline.ask("x")
    assert len(calls) == 2 and "ИСПРАВЬ" in calls[1]
    assert len(out["insight"]) <= 50 and out["insight"].endswith("…")
    assert out["for_you"][0]["text"] == "ок"
