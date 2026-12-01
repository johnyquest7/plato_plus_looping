"""Core unit tests for plato_plus_looping (pure-Python + NumPy + PyTorch)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from plato_loop.med_eval import (
    MedicalMCQ,
    compare_runs_mcnemar,
    exact_mcnemar_pvalue,
    format_mcq_prompt,
    rotate_mcq_choices,
    summarize_mcq_predictions,
)
from plato_loop.med_probes import (
    answer_matches_prediction,
    build_1hop_probes,
    build_2hop_probes,
    split_probes_by_subject,
)
from plato_loop.privacy_guard import scan_directory, scan_text

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore


# --- Privacy Guard Tests ---

def test_privacy_guard_catches_paths_emails_and_secrets():
    dirty_samples = [
        ("win_path", "path = r'C:\\Users\\alice\\Documents\\project'"),
        ("unix_path", "cache = '/home/alice/checkpoints'"),
        ("cloud_path", "save_dir = '/content/drive/MyDrive/artifacts'"),
        ("email", "contact: researcher@gmail.com"),
        ("hf_token", "token = 'hf_abcdefghijklmnopqrstuvwxyz123456'"),
    ]
    for label, text in dirty_samples:
        v = scan_text(text, f"{label}.txt")
        assert len(v) >= 1, f"Expected privacy_guard to flag {label}"


def test_privacy_guard_allows_clean_code_and_noreply_email():
    clean = (
        "repo = 'https://github.com/johnyquest7/plato_plus_looping'\n"
        "author = 'plato-loop-research <research@users.noreply.github.com>'\n"
        "model_id = 'google/gemma-3-1b-it'\n"
    )
    assert scan_text(clean, "clean.py") == []


def test_privacy_guard_catches_forbidden_suffix(tmp_path: Path):
    (tmp_path / "weights.safetensors").write_bytes(b"1234")
    v = scan_directory(tmp_path, include_runtime_identities=False)
    assert any(x.rule == "forbidden_suffix" for x in v)


# --- Medical Evaluation & Forensics Tests ---

def test_rotate_mcq_choices_preserves_correct_answer_text():
    item = MedicalMCQ(
        qid="q0",
        benchmark="medqa_usmle",
        question="Which drug is a biguanide?",
        choices=("Lisinopril", "Metformin", "Amlodipine", "Furosemide"),
        answer_idx=1,
    )
    for shift in range(4):
        rot = rotate_mcq_choices(item, shift)
        assert rot.choices[rot.answer_idx] == "Metformin"


def test_exact_mcnemar_pvalue():
    assert math.isclose(exact_mcnemar_pvalue(0, 0), 1.0)
    assert math.isclose(exact_mcnemar_pvalue(5, 5), 1.0)
    # 10 wrong->right and 0 right->wrong: 2 * (0.5^10) = 2/1024 = 0.001953125
    assert math.isclose(exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, rel_tol=1e-9)


def test_summarize_and_compare_mcnemar():
    base_recs = [
        {"qid": f"q{i}", "gold": 0, "pred": 0 if i < 2 else 1, "gold_prob": 0.6, "margin": 0.5, "brier": 0.1, "truncated": False}
        for i in range(10)
    ]
    cand_recs = [
        {"qid": f"q{i}", "gold": 0, "pred": 0 if i < 9 else 1, "gold_prob": 0.8, "margin": 1.0, "brier": 0.04, "truncated": False}
        for i in range(10)
    ]
    base_sum = summarize_mcq_predictions(base_recs)
    cand_sum = summarize_mcq_predictions(cand_recs)
    assert math.isclose(base_sum["accuracy"], 0.2)
    assert math.isclose(cand_sum["accuracy"], 0.9)

    base_sum["predictions"] = base_recs
    cand_sum["predictions"] = cand_recs
    cmp = compare_runs_mcnemar(
        {"run_name": "base", "macro_avg_accuracy": 0.2, "micro_avg_accuracy": 0.2, "benchmarks": {"b": base_sum}},
        {"run_name": "cand", "macro_avg_accuracy": 0.9, "micro_avg_accuracy": 0.9, "benchmarks": {"b": cand_sum}},
    )
    assert cmp["overall_wrong_to_right"] == 7
    assert cmp["overall_right_to_wrong"] == 0
    assert cmp["overall_mcnemar_p"] < 0.02


def test_format_mcq_prompt_styles():
    item = MedicalMCQ("q1", "medqa", "Sample?", ("A1", "B1", "C1", "D1"), 2)
    raw = format_mcq_prompt(item, prompt_style="raw")
    chat = format_mcq_prompt(item, prompt_style="chat")
    assert raw.endswith("Answer:")
    assert "<start_of_turn>user" in chat and chat.endswith("Answer:")


# --- Medical Probes Tests ---

def test_probes_disjoint_split_and_2hop():
    p1 = build_1hop_probes(templates_per_fact=2)
    cal, test = split_probes_by_subject(p1, cal_fraction=0.65, seed=42)
    cal_keys = {(p.relation, p.subject) for p in cal}
    test_keys = {(p.relation, p.subject) for p in test}
    assert cal_keys.isdisjoint(test_keys)

    p2 = build_2hop_probes()
    assert len(p2) >= 25
    assert all(p.hops == 2 for p in p2)
    assert answer_matches_prediction(" biguan", "biguanide")
    assert not answer_matches_prediction("a", "amoxicillin")


# --- Procrustes & Looped Controller Tests (NumPy / PyTorch) ---

@pytest.mark.skipif(np is None, reason="numpy not installed")
def test_procrustes_exact_recovery_and_pca_roundtrip(tmp_path: Path):
    from plato_loop.procrustes import fit_procrustes, make_control_map

    rng = np.random.default_rng(7)
    n, d = 128, 32
    x = rng.standard_normal((n, d)) + 1.5
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    y = 0.5 * (x - x.mean(axis=0)) @ q + np.linspace(-1.0, 1.0, d)

    pmap = fit_procrustes(x, y, pca_dim=None, scale_mode="norm_match")
    y_hat = pmap.transform(x)
    assert np.allclose(y_hat, y, atol=1e-5)

    pmap_pca = fit_procrustes(x, y, pca_dim=16, scale_mode="norm_match")
    z = pmap_pca.encode_donor_pca(x)
    y_dec = pmap_pca.decode_donor_pca_to_recipient(z)
    assert np.allclose(y_dec, pmap_pca.transform(x), atol=1e-4)

    pmap_pca.save(tmp_path / "pmap")
    loaded = pmap_pca.load(tmp_path / "pmap")
    assert np.allclose(loaded.transform(x), pmap_pca.transform(x), atol=1e-4)

    ctrl = make_control_map(pmap, mode="random_orthogonal", seed=0)
    assert ctrl.rotation.shape == (d, d)


@pytest.mark.skipif(torch is None or np is None, reason="torch/numpy not installed")
def test_k_pass_loop_controller_forward_and_gradients():
    from plato_loop.loop_controller import LoopedGemmaController
    from plato_loop.procrustes import fit_procrustes

    class _ToyLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, hidden_states, **kwargs):
            return (hidden_states + 0.1 * torch.tanh(self.lin(hidden_states)),)

    class _ToyModel(nn.Module):
        def __init__(self, n_layers: int = 8, d: int = 16):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": d})()
            self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_layers)])

        def forward(self, x):
            h = x
            for layer in self.layers:
                h = layer(h)[0]
            return h

    torch.manual_seed(0)
    model = _ToyModel(n_layers=8, d=16)
    x = torch.randn(2, 5, 16)

    # Exact K=1 identity check
    out_plain = model(x).detach()
    ctrl_k1 = LoopedGemmaController(model, loop_start=2, loop_end=5, num_passes=1, bridge_mode="identity").attach()
    out_k1 = model(x).detach()
    ctrl_k1.detach()
    assert torch.allclose(out_plain, out_k1, atol=1e-6)

    # Fit toy Procrustes map and verify K=3 sigmoid gate + pass embeddings + state recording receive gradients
    rng = np.random.default_rng(1)
    pmap = fit_procrustes(rng.standard_normal((40, 16)), rng.standard_normal((40, 16)))

    for b_mode in ("identity", "norm_only", "procrustes"):
        ctrl = LoopedGemmaController(
            model,
            loop_start=2,
            loop_end=5,
            num_passes=3,
            bridge_mode=b_mode,
            procrustes_map=pmap if b_mode == "procrustes" else None,
            reentry_alpha=0.5,
            gate_mode="sigmoid",
            init_gate_prob=0.4,
            use_pass_embeddings=True,
            record_layer_idx=3,
        ).attach()

        out = model(x)
        loss = out.pow(2).mean()
        loss.backward()

        assert ctrl.out_gate.grad is not None and ctrl.out_gate.grad.abs().sum().item() > 0.0
        assert ctrl.pass_embeddings is not None and ctrl.pass_embeddings.grad is not None
        assert ctrl.pass_embeddings.grad.abs().sum().item() > 0.0
        assert set(ctrl.recorded_pass_states.keys()) == {0, 1, 2}
        assert set(ctrl.recorded_exit_states.keys()) == {0, 1, 2}

        # Verify own_parameters() does NOT overlap with model.parameters() in AdamW param groups
        model_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": model_params, "lr": 1e-4}, {"params": ctrl.own_parameters(), "lr": 1e-3}])
        assert len(opt.param_groups) == 2

        ctrl.detach()
        model.zero_grad()


@pytest.mark.skipif(torch is None or np is None, reason="torch/numpy not installed")
def test_phase1d_cross_model_dark_memory_scoring():
    from plato_loop.phase1d_cross_plato import _score_cross_model_records

    # 4 questions: base wrong on Q0, Q1, Q2; teacher right on Q0, Q1; candidate recovers Q0 and Q1
    base = [
        {"qid": "q0", "benchmark": "medqa_usmle", "gold": 0, "pred": 1, "gold_prob": 0.2, "margin": 0.3, "brier": 0.2, "truncated": False},
        {"qid": "q1", "benchmark": "mmlu_professional_medicine", "gold": 1, "pred": 2, "gold_prob": 0.2, "margin": 0.3, "brier": 0.2, "truncated": False},
        {"qid": "q2", "benchmark": "medqa_usmle", "gold": 2, "pred": 0, "gold_prob": 0.2, "margin": 0.3, "brier": 0.2, "truncated": False},
        {"qid": "q3", "benchmark": "mmlu_professional_medicine", "gold": 3, "pred": 3, "gold_prob": 0.8, "margin": 1.0, "brier": 0.04, "truncated": False},
    ]
    teacher = [
        {"qid": "q0", "benchmark": "medqa_usmle", "gold": 0, "pred": 0, "gold_prob": 0.9, "margin": 1.5, "brier": 0.01, "truncated": False},
        {"qid": "q1", "benchmark": "mmlu_professional_medicine", "gold": 1, "pred": 1, "gold_prob": 0.9, "margin": 1.5, "brier": 0.01, "truncated": False},
        {"qid": "q2", "benchmark": "medqa_usmle", "gold": 2, "pred": 1, "gold_prob": 0.2, "margin": 0.3, "brier": 0.2, "truncated": False},
        {"qid": "q3", "benchmark": "mmlu_professional_medicine", "gold": 3, "pred": 3, "gold_prob": 0.9, "margin": 1.5, "brier": 0.01, "truncated": False},
    ]
    cand = [
        {"qid": "q0", "benchmark": "medqa_usmle", "gold": 0, "pred": 0, "gold_prob": 0.7, "margin": 0.8, "brier": 0.05, "truncated": False},
        {"qid": "q1", "benchmark": "mmlu_professional_medicine", "gold": 1, "pred": 1, "gold_prob": 0.7, "margin": 0.8, "brier": 0.05, "truncated": False},
        {"qid": "q2", "benchmark": "medqa_usmle", "gold": 2, "pred": 0, "gold_prob": 0.2, "margin": 0.3, "brier": 0.2, "truncated": False},
        {"qid": "q3", "benchmark": "mmlu_professional_medicine", "gold": 3, "pred": 3, "gold_prob": 0.8, "margin": 1.0, "brier": 0.04, "truncated": False},
    ]
    m = _score_cross_model_records(cand, base, teacher)
    assert m["dark_memory_total"] == 2
    assert m["dark_memory_recovered"] == 2
    assert math.isclose(m["dark_memory_recovery_rate"], 1.0)
    assert math.isclose(m["overall_accuracy"], 0.75)
    assert m["wrong_to_right"] == 2 and m["right_to_wrong"] == 0


@pytest.mark.skipif(torch is None or np is None, reason="torch/numpy not installed")
def test_balanced_mcq_and_mcq_loss_gradients():
    from plato_loop.med_qa_data import balance_mcq_letter_distribution
    from plato_loop.train_loop_plato import compute_mcq_loss

    items = [
        MedicalMCQ(f"q{i}", "medqa", f"Question {i}?", ("OptA", "OptB", "OptC", "OptD"), 0)
        for i in range(40)
    ]
    bal = balance_mcq_letter_distribution(items, seed=42)
    counts = [sum(1 for x in bal if x.answer_idx == k) for k in range(4)]
    assert counts == [10, 10, 10, 10]
    for it in bal:
        assert it.choices[it.answer_idx] == "OptA"

    logits = torch.randn(2, 32, requires_grad=True)
    opt_ids = [[1, 2], [3, 4], [5, 6], [7, 8]]
    loss, acc = compute_mcq_loss(
        logits, opt_ids, torch.tensor([1, 2]), torch.tensor([3, 5]), vocab_ce_weight=0.2
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert 0.0 <= acc <= 1.0
    assert logits.grad is not None and logits.grad.abs().sum().item() > 0.0
