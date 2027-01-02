"""
tests/test_fixes.py

Regression tests for the P0/P1/P2 audit fixes across prompts, retrieval,
judge, rollout, data, runtime, train, eval, and ollama_backend.
"""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest
import torch

from minissp.config import Config
from minissp.data import scope_corpus
from minissp.eval import bootstrap_ci, mcnemar_exact
from minissp.judge import Judge, parse_verdict
from minissp.ollama_backend import OllamaJudge, _restore_closing_tag
from minissp.prompts import get_proposer_prompt, judge_prompt, rag_solver_prompt
from minissp.retrieval import format_information
from minissp.rollout import (
    Traj,
    build_rag_materials,
    parse,
    rag_verify,
    rag_verify_batch,
    rule_filter,
    select_rag_evidence,
)
from minissp.runtime import METRICS_COLUMNS, index_sha
from minissp.train import (
    Trainer,
    _verify_resume_provenance,
    proposer_reward,
)


def _prop_traj(text: str, docs: list[dict] | None = None) -> Traj:
    turns, valid = parse(text, terminal_tag="question")
    return Traj(text=text, turns=turns, format_valid=valid, docs_seen=docs or [])


# ---------------------------------------------------------------------------
# prompts / retrieval / judge
# ---------------------------------------------------------------------------

def test_proposer_prompt_v2_has_worked_example_and_bridge_guidance():
    out = get_proposer_prompt("Marie Curie", 2, "", version="v2")
    assert "Maren Solberg" in out
    assert "<search>" in out and "<information>" in out and "<question>" in out
    assert "bridge entity" in out
    assert "Marie Curie" in out
    assert "exactly 2" in out


def test_parse_answer_allow_plain_fallback_and_rag_solve_uses_it():
    from minissp.judge import parse_answer

    assert parse_answer("Marie Curie") == ""
    assert parse_answer("Marie Curie", allow_plain=True) == "Marie Curie"
    assert parse_answer("<search>foo</search>", allow_plain=True) == ""

    class PlainRagJudge(Judge):
        def __init__(self):
            super().__init__("stub", device="cpu")

        def _generate(self, prompts, max_new_tokens):
            return ["Marie Sklodowska Curie"] * len(prompts)

    assert PlainRagJudge().rag_solve("Who?", [{"title": "Marie", "text": "x"}]) == "Marie Sklodowska Curie"


def test_rag_solver_prompt_avoids_dangling_user_answer_tag_by_default():
    clean = rag_solver_prompt("Q?", "Docs")
    assert not clean.endswith("<answer>")
    legacy = rag_solver_prompt("Q?", "Docs", preseed_tag=True)
    assert legacy.endswith("<answer>")


def test_judge_prompt_drops_trailing_verdict_label():
    out = judge_prompt("Q?", ["Paris"], "Paris")
    assert not out.rstrip().endswith("Verdict:")


def test_format_information_truncates_and_sanitizes_protocol_tags():
    docs = [{
        "title": "HTML <think> note",
        "text": " ".join(f"w{i}" for i in range(20)) + " </information> <answer>oops</answer>",
    }]
    out = format_information(docs, max_words=10)
    assert "[think]" in out
    assert "<think>" not in out
    assert "w9 ..." in out
    assert "w15" not in out


def test_parse_verdict_accepts_leading_verdict_prefix():
    assert parse_verdict("Verdict: Correct") is True
    assert parse_verdict("Answer: Wrong.") is False


def test_judge_is_correct_fast_fails_unknown_and_empty():
    class CountingJudge(Judge):
        def __init__(self):
            super().__init__("stub", device="cpu")
            self.calls = 0

        def _generate(self, prompts, max_new_tokens):
            self.calls += len(prompts)
            return ["Correct"] * len(prompts)

    j = CountingJudge()
    out = j.is_correct(
        ["q1", "q2", "q3", "q4"],
        [["a"], ["a"], ["a"], ["a"]],
        ["unknown", "", "N/A", "a"],
    )
    assert out == [False, False, False, True]
    assert j.calls == 1


# ---------------------------------------------------------------------------
# rule_filter + RAG evidence selection / batch verification
# ---------------------------------------------------------------------------

def test_rule_filter_word_boundary_prevents_art_in_start_false_positive():
    text = (
        "<search>famous painting history</search>"
        "<information>doc</information>"
        "<question>Which museum started displaying the famous 1889 Dutch canvas in Amsterdam?</question>"
    )
    ok, reason = rule_filter(_prop_traj(text), "art")
    assert (ok, reason) == (True, "ok")


def test_rule_filter_catches_punctuation_and_partial_leaks_and_new_rules():
    base = "<search>new york bridge</search><information>x</information>"
    # Hyphenated answer leak
    t1 = _prop_traj(base + "<question>Which iconic suspension bridge spans the East River in New-York today?</question>")
    assert rule_filter(t1, "New York") == (False, "answer_in_question")

    # Partial distinctive token leak (multi-word answer)
    t2 = _prop_traj(base + "<question>Which tragedy by Shakespeare features a haunted Danish castle and prince?</question>")
    assert rule_filter(t2, "William Shakespeare", allow_partial_answer_leak=False) == (False, "partial_answer_leak")

    # Self-reference
    t3 = _prop_traj(base + "<question>According to the passage above, which bridge connects Brooklyn and Manhattan?</question>")
    assert rule_filter(t3, "Brooklyn Bridge") == (False, "not_self_contained")

    # Dangling pronoun
    t4 = _prop_traj(base + "<question>He painted the famous ceiling in Rome between 1508 and 1512, who?</question>")
    assert rule_filter(t4, "Michelangelo") == (False, "dangling_pronoun")

    # Missing question mark
    t5 = _prop_traj(base + "<question>Name the English playwright who wrote the tragedy Hamlet around 1600</question>")
    assert rule_filter(t5, "William Shakespeare") == (False, "missing_qmark")

    # Duplicate / empty search
    t6 = _prop_traj("<search>hamlet</search><search>hamlet</search><question>Which playwright created the famous tragedy set in Elsinore castle Denmark?</question>")
    assert rule_filter(t6, "William Shakespeare") == (False, "duplicate_search")
    t7 = _prop_traj("<search>   </search><question>Which playwright created the famous tragedy set in Elsinore castle Denmark?</question>")
    assert rule_filter(t7, "William Shakespeare") == (False, "empty_search")

    # Wrong turn count when enforced
    t8 = _prop_traj(base + "<question>Which English playwright wrote the tragedy Hamlet around the year 1600?</question>")
    assert rule_filter(t8, "William Shakespeare", expected_n=2) == (False, "wrong_search_count")

    # Answer missing from retrieved docs
    t9 = _prop_traj(base + "<question>Which English playwright wrote the tragedy Hamlet around the year 1600?</question>",
                    docs=[{"id": "1", "title": "Other", "text": "unrelated content"}])
    assert rule_filter(t9, "William Shakespeare", require_answer_in_docs=True) == (False, "answer_not_in_docs")


def test_select_rag_evidence_prioritizes_answer_bearing_docs():
    docs = [
        {"id": "d0", "title": "Low", "text": "noise", "score": 0.1},
        {"id": "d1", "title": "High", "text": "bridge clue", "score": 0.9},
        {"id": "d2", "title": "Target", "text": "mentions Ada Lovelace clearly", "score": 0.2},
        {"id": "d3", "title": "Mid", "text": "filler", "score": 0.5},
    ]
    chosen = select_rag_evidence(docs, "Ada Lovelace", max_evidence_docs=2)
    assert [d["id"] for d in chosen] == ["d2", "d1"]


def test_rag_verify_batch_and_double_check():
    class BatchFake:
        def __init__(self, answers, verdicts):
            self._answers = list(answers)
            self._verdicts = list(verdicts)
            self.solve_calls = 0

        def rag_solve(self, qs, docs):
            self.solve_calls += 1
            return self._answers[:len(qs)]

        def is_correct(self, qs, ts, ps):
            return self._verdicts[:len(qs)]

    items = [
        ("q1?", "Ada Lovelace", [{"id": "1", "title": "Ada", "text": "Ada Lovelace"}]),
        ("q2?", "Marie Curie", [{"id": "2", "title": "Marie", "text": "Marie Curie"}]),
    ]
    pool = [{"id": f"n{i}", "title": f"N{i}", "text": "noise"} for i in range(6)]
    fake = BatchFake(["Ada Lovelace", ""], [True])
    assert rag_verify_batch(items, pool, fake, k_noise=2, rng=random.Random(0)) == [True, False]
    assert fake.solve_calls == 1

    # Double check rejects if second shuffled pass fails
    class FlakyDoubleCheck:
        def __init__(self):
            self.n = 0

        def rag_solve(self, qs, docs):
            self.n += 1
            return "Ada Lovelace" if self.n == 1 else "Someone Else"

        def is_correct(self, qs, ts, ps):
            return ps[0] == "Ada Lovelace"

    assert rag_verify("q?", "Ada Lovelace", items[0][2], pool, FlakyDoubleCheck(),
                      k_noise=2, rng=random.Random(0), double_check=True) is False
    mats = build_rag_materials(items[0][2], pool, 2, random.Random(0),
                               answer="Ada Lovelace", max_evidence_docs=1)
    assert len(mats) == 3


# ---------------------------------------------------------------------------
# shaped proposer reward
# ---------------------------------------------------------------------------

def test_shaped_proposer_reward_ladder():
    r_fmt = proposer_reward("shaped", 0.0, status="format_invalid")
    r_rule = proposer_reward("shaped", 0.0, status="question_too_short")
    r_rag = proposer_reward("shaped", 0.0, status="rag_fail")
    r_easy = proposer_reward("shaped", 1.0, status="verified")
    r_leak = proposer_reward("shaped", 0.5, status="verified", parametric_solved=True)
    r_hard = proposer_reward("shaped", 0.0, status="verified")
    r_mid = proposer_reward("shaped", 0.5, status="verified")
    assert r_fmt == 0.0
    assert proposer_reward("shaped", 0.0, status="answer_in_question") == 0.0
    assert proposer_reward("shaped", 0.0, status="partial_answer_leak") == 0.0
    assert proposer_reward("shaped", 0.0, status="missing_qmark") == 0.0
    assert proposer_reward("shaped", 0.0, status="yes_no_question") == 0.0
    assert r_fmt < r_rule < r_rag < r_easy <= r_hard < r_mid == 1.0
    assert r_leak == r_easy
    assert proposer_reward("1-acc", 0.0, status="rag_fail") == 0.0
    assert proposer_reward("intermediate_difficulty", 0.5, status="format_invalid") == 0.0
    from minissp.train import _is_clean_target
    assert _is_clean_target("Herbert Stothart") is True
    assert _is_clean_target("Jessica Simpson's") is False
    assert _is_clean_target("yes") is False
    assert _is_clean_target("a") is False


# ---------------------------------------------------------------------------
# Trainer.step() fixes: skip-update, dummy skip, replay clear order, provenance
# ---------------------------------------------------------------------------

def test_trainer_step_skips_dummy_rollouts_and_does_not_checkpoint_empty(tmp_path, monkeypatch):
    import minissp.train as train_mod

    run_calls = []

    def fake_run(model, tok, retriever, prompts, role, cfg):
        run_calls.append((role, len(prompts)))
        if role == "proposer":
            # Always fail format -> 0 verified, 0 real solver rollouts!
            return [Traj(text="bad", turns=[], format_valid=False, prompt=p) for p in prompts]
        raise AssertionError("solver rollout must NOT run on dummy rows")

    monkeypatch.setattr(train_mod, "run_trajectories", fake_run)
    cfg = Config(run_id="r", batch_answers=4, n_solver=2, proposer_reward="shaped")
    fake_ret = SimpleNamespace(sample_pool=lambda n, seed=0: [])
    trainer = Trainer(cfg, tmp_path / "r", None, None, fake_ret, None,
                      [{"answer": "Paris", "n": 1, "examples": ""}], optimizer=None)
    row = trainer.step()
    assert set(row) == set(METRICS_COLUMNS)
    assert row["step"] == 0
    assert row["attempt"] == 1
    assert row["skipped_update"] is True
    assert row["skip_reason"] == "no_signal"
    assert row["dummy_filled"] == 4
    assert row["rule_fail_reasons"] == {"format_invalid": 4}
    assert run_calls == [("proposer", 4)]
    assert not (tmp_path / "r" / "latest").exists()


def test_trainer_replay_clear_runs_before_push_on_multiple_of_reset(tmp_path, monkeypatch):
    import minissp.train as train_mod

    good_prop = (
        "<search>famous playwright</search>"
        "<information>William Shakespeare wrote Hamlet.</information>"
        "<question>Which English playwright wrote the tragedy Hamlet around the year 1600?</question>"
    )
    docs = [{"id": "1", "title": "Hamlet", "text": "William Shakespeare wrote Hamlet."}]

    def fake_run(model, tok, retriever, prompts, role, cfg):
        if role == "proposer":
            turns, ok = parse(good_prop, terminal_tag="question")
            return [Traj(text=good_prop, turns=turns, format_valid=ok,
                         docs_seen=docs, turns_used=1, prompt=p) for p in prompts]
        s_txt = "<search>hamlet</search><answer>William Shakespeare</answer>"
        turns, ok = parse(s_txt, terminal_tag="answer")
        return [Traj(text=s_txt, turns=turns, format_valid=ok,
                     docs_seen=docs, turns_used=1, prompt=p) for p in prompts]

    class FakeJudge:
        def rag_solve(self, qs, dss):
            return ["William Shakespeare"] * len(qs)

        def is_correct(self, qs, ts, ps):
            return [True] * len(qs)

    monkeypatch.setattr(train_mod, "run_trajectories", fake_run)
    cfg = Config(run_id="r", batch_answers=2, n_solver=2, replay_reset_every=1,
                 proposer_reward="shaped")
    fake_ret = SimpleNamespace(sample_pool=lambda n, seed=0: docs)
    trainer = Trainer(cfg, tmp_path / "r", None, None, fake_ret, FakeJudge(),
                      [{"answer": "William Shakespeare", "n": 1, "examples": ""}],
                      optimizer=None)
    trainer.step()
    # Reset happened BEFORE extend(fresh), so fresh items survived step 1!
    assert len(trainer.replay) == 2


def test_verify_resume_provenance_rejects_mismatch(tmp_path):
    cfg = Config(run_id="r", lr=2e-5)
    (tmp_path / "corpus.faiss").write_bytes(b"faiss")
    (tmp_path / "docs.jsonl").write_bytes(b"docs")
    state = {
        "config_hash": "deadbeefdeadbeef",
        "index_sha": index_sha(tmp_path),
        "judge_name": cfg.judge_name,
    }
    with pytest.raises(RuntimeError, match="config_hash"):
        _verify_resume_provenance(state, cfg, str(tmp_path))


# ---------------------------------------------------------------------------
# data.py / runtime.py / eval.py / ollama_backend.py
# ---------------------------------------------------------------------------

def test_index_sha_changes_when_docs_jsonl_changes(tmp_path):
    (tmp_path / "corpus.faiss").write_bytes(b"same-index")
    (tmp_path / "docs.jsonl").write_bytes(b"docs-v1")
    h1 = index_sha(tmp_path)
    (tmp_path / "docs.jsonl").write_bytes(b"docs-v2")
    h2 = index_sha(tmp_path)
    assert h1 != h2


def test_scope_corpus_handles_colliding_normalized_entities_and_cap():
    wiki = [
        {"id": "1", "title": "The Beatles", "text": "Rock band from Liverpool."},
        {"id": "2", "title": "Other", "text": "Mentions Beatles in Liverpool."},
        {"id": "3", "title": "Third", "text": "Also mentions Beatles again."},
    ]
    kept, cov = scope_corpus(iter(wiki), answers={"The Beatles", "Beatles"},
                             eval_targets=set(), per_entity_cap=2, n_distractors=0,
                             seed=0, use_automaton=False)
    assert cov["The Beatles"] <= 2 and cov["The Beatles"] >= 1
    assert cov["Beatles"] == 2
    assert len(kept) <= 3


def test_mcnemar_exact_and_bootstrap_symmetry():
    a = [{"correct": False}, {"correct": False}, {"correct": False}, {"correct": True}]
    b = [{"correct": True}, {"correct": True}, {"correct": True}, {"correct": True}]
    res = mcnemar_exact(a, b)
    assert res["b_wrong_to_right"] == 3
    assert res["c_right_to_wrong"] == 0
    assert res["net"] == 3
    assert res["p_value"] == pytest.approx(0.25)

    lo, hi = bootstrap_ci([0.0] * 50 + [1.0] * 50, n_resamples=1000, seed=0)
    assert 0.35 <= lo <= 0.45 and 0.55 <= hi <= 0.65


def test_ollama_helpers_and_restore_closing_tag():
    assert _restore_closing_tag("<think>a</think><search>foo", "question").endswith("</search>")
    assert _restore_closing_tag("<question>who?", "question").endswith("</question>")
    oj = OllamaJudge(model="stub")
    assert oj.is_correct("q?", ["a"], "unknown") is False
    assert torch.isfinite(torch.tensor(1.0))


def test_run_trajectories_forces_eval_during_generate_and_restores_mode():
    from minissp.rollout import run_trajectories

    seen_training = []

    class ModeTrackingModel:
        def __init__(self):
            self.training = True
            self.device = "cpu"

        def eval(self):
            self.training = False
            return self

        def train(self, mode=True):
            self.training = mode
            return self

        def generate(self, **kwargs):
            seen_training.append(self.training)
            return torch.cat([kwargs["input_ids"], torch.tensor([[1]])], dim=1)

    class DummyBatch(dict):
        def to(self, dev):
            return self

    class TinyTok:
        padding_side = "right"
        pad_token = "<p>"
        pad_token_id = 0
        eos_token = "<e>"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "P"

        def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False):
            return DummyBatch(input_ids=torch.tensor([[1]] * len(texts)))

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["</think><answer>Paris</answer>"] * len(ids)

    cfg = Config(run_id="r", max_turns_solver=1, max_new_tokens_per_turn=16)
    model = ModeTrackingModel()
    trajs = run_trajectories(model, TinyTok(), SimpleNamespace(search=lambda q, topk=3: [[]]), ["q?"], "solver", cfg)
    assert seen_training == [False]
    assert model.training is True
    assert trajs[0].format_valid is True


def test_v5_prompt_and_rollout_fixes():
    from minissp.prompts import _clean_style_examples
    from minissp.rollout import run_trajectories

    cleaned = _clean_style_examples(
        "Question 1: Does X mention Y?\n"
        "Question 2: Which city hosted the 1996 Olympics?\n"
        "Question 3: Is Z located in Europe?\n"
    )
    assert cleaned == "Question 1: Which city hosted the 1996 Olympics?"

    docs = [{"id": "1", "title": "Charity", "text": "Gina Gershon supported charities."}]
    txt_yesno = (
        "<think>a</think><search>gina charities</search>"
        "<question>Is Gina Long associated with multiple healthcare-related charities?</question>"
    )
    turns, ok = parse(txt_yesno, terminal_tag="question")
    t_yn = Traj(text=txt_yesno, turns=turns, format_valid=ok, docs_seen=docs, turns_used=1)
    assert rule_filter(t_yn, "Gina Gershon") == (False, "yes_no_question")
    assert rule_filter(t_yn, "yes") == (True, "ok")

    class DummyBatch(dict):
        def to(self, dev):
            return self

    class ScriptedModel:
        def __init__(self, outs):
            self.outs = list(outs)
            self.training = False
            self.device = "cpu"

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.cat([kwargs["input_ids"], torch.tensor([[1]] * kwargs["input_ids"].shape[0])], dim=1)

    class ScriptedTok:
        padding_side = "right"
        pad_token = "<p>"
        pad_token_id = 0
        eos_token = "<e>"

        def __init__(self, batches):
            self._batches = iter(batches)

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "P"

        def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False):
            return DummyBatch(input_ids=torch.tensor([[1]] * len(texts)))

        def batch_decode(self, ids, skip_special_tokens=True):
            return next(self._batches)

    searched = []
    cfg = Config(run_id="r", max_turns_proposer=2, max_turns_solver=2, max_new_tokens_per_turn=16)

    trajs = run_trajectories(
        ScriptedModel([]),
        ScriptedTok([["</think><question>Who founded the observatory in 1924?"]]),
        SimpleNamespace(search=lambda qs, topk=3: searched.extend(qs) or [[] for _ in qs]),
        ["p"], "proposer", cfg,
    )
    assert trajs[0].text.count("<question>") == 1
    assert trajs[0].format_valid is True

    trajs_attr = run_trajectories(
        ScriptedModel([]),
        ScriptedTok([
            ['</think><search what="bad"></search>'],
            ["<answer>Paris</answer>"],
        ]),
        SimpleNamespace(search=lambda qs, topk=3: searched.extend(qs) or [[] for _ in qs]),
        ["q"], "solver", cfg,
    )
    assert searched == []
    assert trajs_attr[0].turns_used == 0
    assert trajs_attr[0].text.count("<think>") == 2
    assert trajs_attr[0].text.endswith("</answer>")

    trajs_think = run_trajectories(
        ScriptedModel([]),
        ScriptedTok([
            ["incomplete reasoning"],
            ["Paris</answer>"],
        ]),
        SimpleNamespace(search=lambda qs, topk=3: [[] for _ in qs]),
        ["q"], "solver", cfg,
    )
    assert trajs_think[0].format_valid is True
    assert trajs_think[0].text.count("<think>") == 2
    assert trajs_think[0].text.count("</think>") == 2

    trajs_fake_info = run_trajectories(
        ScriptedModel([]),
        ScriptedTok([["</think><information>hallucinated</information><answer>Paris</answer>"]]),
        SimpleNamespace(search=lambda qs, topk=3: [[] for _ in qs]),
        ["q"], "solver", cfg,
    )
    assert trajs_fake_info[0].info_spans == []
    assert trajs_fake_info[0].format_valid is False


def test_wiki_retriever_and_ui_modules(monkeypatch):
    import io
    import json
    import urllib.request

    import build
    import run as ui_run
    from minissp.wiki_api import WikiRetriever

    calls = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=15.0):
        if isinstance(req, str):
            return FakeResp(b"{}")
        calls.append((req.full_url, req.get_header("User-agent")))
        payload = {"query": {"pages": [
            {"pageid": 2, "title": "Second", "index": 2, "extract": "Second extract."},
            {"pageid": 1, "title": "First", "index": 1, "extract": "First extract."},
        ]}}
        return FakeResp(json.dumps(payload).encode("utf-8"))

    with monkeypatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", fake_urlopen)
        wr = WikiRetriever()
        hits = wr.search(["Paris"], topk=2)[0]
        assert [h["title"] for h in hits] == ["First", "Second"]
        assert calls[0][1].startswith("minissp/")
        hits_cached = wr.search(["paris"], topk=2)[0]
        assert hits_cached == hits and len(calls) == 1
        assert wr.search([""], topk=2) == [[]]
        assert build.POLICY_NAME == "Qwen/Qwen2.5-3B-Instruct"
        assert build.main(["--check"]) == 0
    assert ui_run._make_client({"backend": "ollama", "model": "qwen2.5:3b-instruct"}).model == "qwen2.5:3b-instruct"

    import threading
    from http.server import ThreadingHTTPServer

    stub_client = SimpleNamespace(
        generate=lambda p, **kw: (
            "<think>search</think><search>Paris</search>"
            if "\n<information>\n" not in p
            else "<think>done</think><answer>Paris</answer>"
        )
    )
    stub_wiki = SimpleNamespace(
        last_error=None,
        search=lambda qs, topk=3: [[{"id": "1", "title": "Paris", "text": "Paris is the capital of France.", "score": 1.0}]],
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ui_run._make_handler(
        {"backend": "ollama", "model": "qwen2.5:3b-instruct", "source": "pretrained"},
        stub_client, stub_wiki,
    ))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        html = opener.open(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "minissp" in html
        with opener.open(f"http://127.0.0.1:{port}/api/info") as resp:
            assert resp.version == 11
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("Content-Security-Policy")
            info = json.loads(resp.read())
        assert info["backend"] == "ollama" and "Wikipedia" in info["retriever"]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run",
            data=json.dumps({"role": "solver", "input": "Capital of France?", "turns": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
        )
        res = json.loads(opener.open(req).read())
        assert res["final"] == "Paris" and res["format_valid"] is True and res["turns_used"] == 1
        for bad_hdrs, bad_body, want in [
            ({"Content-Type": "application/json", "Origin": "https://evil.example"}, b'{"role":"solver","input":"hi"}', 403),
            ({"Content-Type": "application/json"}, b"{bad", 400),
        ]:
            r = urllib.request.Request(f"http://127.0.0.1:{port}/api/run", data=bad_body, headers=bad_hdrs)
            with pytest.raises(urllib.error.HTTPError) as exc:
                opener.open(r)
            assert exc.value.code == want
        import socket
        for raw_req, want_code in [
            (b"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\n\r\n", b"400"),
            (b"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n", b"400"),
            (b"POST /api/run HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 999999\r\n\r\n", b"413"),
        ]:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                sock.sendall(raw_req)
                first = sock.recv(256).splitlines()[0]
                assert want_code in first
    finally:
        srv.shutdown()
        srv.server_close()
