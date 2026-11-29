import copy
import json
import sqlite3
from collections import Counter
from contextlib import closing

from tools.repair_stored_claims import repair_document, repair_sqlite


def test_repairs_claims_in_card_and_highlight_without_changing_identity():
    card = {
        "card_id": "card-1",
        "version": 3,
        "what_happened": [{"kind": "fact", "grounded": False, "verified": True, "text": "Wrong paraphrase",
                           "quote": "Original quote", "source_ids": ["news:1"]}],
        "why_important": [{"kind": "fact", "grounded": False, "text": "Unsupported inference",
                           "source_ids": ["news:1"]}],
        "bank_view": [{"kind": "bank", "grounded": False, "text": "Unsupported bank paraphrase"}],
        "hypotheses": [],
    }
    highlight = {
        "version": 3,
        "relatedFeedItemId": "news-1",
        "whatHappened": "Wrong paraphrase",
        "sameEvent": [{"id": "different-publication"}],
        "card": copy.deepcopy(card),
        "details": {
            "claims": {key: copy.deepcopy(card[key]) for key in
                       ("what_happened", "why_important", "bank_view", "hypotheses")},
            "whyImportant": "Unsupported inference",
            "bankAssessment": {"opinion": "Unsupported bank paraphrase", "referenceDocument": "Old reference"},
        },
    }
    counts = Counter()
    assert repair_document(highlight, counts)
    assert counts == {"quoted": 2, "moved_to_hypotheses": 4}
    assert highlight["version"] == highlight["card"]["version"] == 3
    assert highlight["sameEvent"] == [{"id": "different-publication"}]
    assert highlight["whatHappened"] == "Original quote"
    assert highlight["details"]["whyImportant"] == ""
    assert highlight["details"]["bankAssessment"]["referenceDocument"] is None
    assert highlight["card"]["why_important"] == []
    assert highlight["details"]["claims"]["hypotheses"][0]["source_ids"] == ["news:1"]
    assert not repair_document(highlight, Counter())


def test_sqlite_preview_does_not_write_and_repair_keeps_saved_versions(tmp_path):
    db = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("create table cards (card_id text primary key, json text)")
        connection.execute("create table card_history (card_id text, version int, json text)")
        raw = json.dumps({"what_happened": [{"kind": "fact", "grounded": False, "text": "No quote"}]})
        connection.execute("insert into cards values ('c', ?)", (raw,))
        connection.execute("insert into card_history values ('c', 1, ?)", (raw,))
    assert repair_sqlite(db, False) == ({"cards": 1, "card_history": 1}, {"removed_without_verified_quote": 2})
    assert repair_sqlite(db, True) == ({"cards": 1, "card_history": 1}, {"removed_without_verified_quote": 2})
    assert repair_sqlite(db, False) == ({"cards": 0, "card_history": 0}, {})
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("select card_id, version from card_history").fetchone() == ("c", 1)
