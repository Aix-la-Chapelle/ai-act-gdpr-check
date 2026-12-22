"""Chapter classifier: data handling runs everywhere; the PyTorch part only with the [ml] extra."""

import json

import pytest

from ai_act_gdpr_check import chapter_model as cm


def row(law, kind, number, chapter, text, paragraph="1"):
    return {"law": law, "kind": kind, "number": number, "chapter": chapter, "paragraph": paragraph,
            "text": text}


def test_labels_use_the_chapter_number_and_one_label_for_annexes():
    assert cm.label_of(row("ai_act", "article", "6", "Chapter III: HIGH-RISK AI SYSTEMS", "x")) == "ai_act:III"
    assert cm.label_of(row("gdpr", "article", "5", "Chapter II: Principles", "x")) == "gdpr:II"
    assert cm.label_of(row("ai_act", "annex", "III", "", "x")) == "ai_act:annexes"


def test_split_keeps_all_paragraphs_of_an_article_on_one_side():
    rows = [row("gdpr", "article", str(n), "Chapter II: Principles", "t", paragraph=str(p))
            for n in range(1, 60) for p in range(1, 4)]
    train, test = cm.split(rows, share=5)
    assert train and test
    assert not {cm.group_of(r) for r in train} & {cm.group_of(r) for r in test}
    assert cm.split(rows, share=5) == (train, test)  # deterministic


def test_encode_pads_truncates_and_never_uses_the_padding_id_for_words():
    ids = cm.encode("high-risk AI systems shall be registered", max_len=8)
    assert len(ids) == 8
    words = [i for i in ids if i != 0]
    assert words and all(0 < i < cm.BUCKETS for i in words)
    assert len(cm.encode("word " * 1000, max_len=8)) == 8


def test_scores_skip_classes_missing_from_the_test_set():
    s = cm.scores(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b", "c"])
    assert s["accuracy"] == pytest.approx(0.667, abs=1e-3)
    assert s["macro_f1"] == pytest.approx(0.667, abs=1e-3)  # "c" is not averaged in


def test_load_rows_reads_both_laws(tmp_path):
    (tmp_path / "processed").mkdir()
    for law in ("ai_act", "gdpr"):
        r = row(law, "article", "1", "Chapter I: General provisions", "text")
        (tmp_path / "processed" / f"{law}.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
    assert [r["law"] for r in cm.load_rows(tmp_path)] == ["ai_act", "gdpr"]


def test_training_learns_and_onnx_gives_the_same_answers(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch.set_num_threads(1)
    texts = {0: "personal data controller processing consent", 1: "high-risk ai system provider conformity"}
    x = [cm.encode(texts[i % 2] + f" extra{i}") for i in range(40)]
    y = [i % 2 for i in range(40)]
    model = cm.train(x, y, n_labels=2, cfg=cm.Config(epochs=15, dim=16))
    assert cm.predict_torch(model, x) == y
    path = tmp_path / "m.onnx"
    cm.export_onnx(model, path)
    same = cm.parity(model, cm.onnx_session(path), x)
    assert same["same_answers"] == same["n"] and same["max_abs_diff"] < 1e-4
