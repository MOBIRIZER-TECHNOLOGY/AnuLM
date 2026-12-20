"""LoRA in the multi-task trainer (anulm/multimodal/omni_train.py --lora-r; AGENT_DISTILL_PLAN.md, Phase 4).

Why LoRA here: every full tool-training round so far pushed chat held-out past its 3.30 gate (the
kept model is at 3.2915). Adapters on attention only, base weights and projectors frozen, move less
of the model. What must hold:
- only the adapters train (no backbone weight, no audio or vision projector);
- the saved checkpoint is an ordinary merged model, the same function as the adapted one, so the
  gates, export_omni.py and the phone load it unchanged;
- a resumed run continues from the adapters it saved, not from fresh zeros.

    python -X utf8 -m tests.test_omni_lora
"""
import argparse
import sys

import torch

from anulm.model import AnuLM
from tests.test_model import tiny


def _base():
    torch.manual_seed(0)
    cfg = tiny(bias_update_rate=0.1)
    return cfg, {k: v.clone() for k, v in AnuLM(cfg).state_dict().items()}


def _adapted(cfg, sd, r=4):
    from anulm.lora import apply_lora
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    apply_lora(m, r=r, alpha=8.0)
    return m


def _one_step(m, cfg):
    from anulm.lora import lora_parameters
    x = torch.randint(0, cfg.vocab_size, (2, 16), generator=torch.Generator().manual_seed(1))
    opt = torch.optim.AdamW(lora_parameters(m), lr=1e-2)
    m.train()
    _, loss = m(x, x)
    loss.backward()
    opt.step()
    m.update_expert_biases()
    m.eval()
    return x


def test_merged_state_dict_is_a_plain_checkpoint_of_the_same_model():
    from anulm.lora import merged_state_dict
    cfg, sd = _base()
    m = _adapted(cfg, sd)
    x = _one_step(m, cfg)
    merged = merged_state_dict(m)
    assert set(merged) == set(sd), "merged keys must be the plain model's keys"
    plain = AnuLM(cfg).eval()
    plain.load_state_dict(merged)
    with torch.no_grad():
        want, _ = m(x)
        got, _ = plain(x)
    assert (want - got).abs().max().item() < 1e-5


def test_merged_state_dict_leaves_the_adapters_training():
    from anulm.lora import LoRALinear, merged_state_dict
    cfg, sd = _base()
    m = _adapted(cfg, sd)
    _one_step(m, cfg)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    merged_state_dict(m)
    assert any(isinstance(x, LoRALinear) for x in m.modules()), "the model must stay wrapped"
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def test_with_lora_only_the_adapters_are_given_to_the_optimizer():
    from anulm.multimodal.omni_train import optimizer_groups, setup_lora
    cfg, sd = _base()
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    proj = torch.nn.Linear(4, cfg.hidden_size)
    args = argparse.Namespace(lr=1e-4, proj_lr=1e-3, lora_r=4, lora_alpha=8.0, lora_targets=None)
    setup_lora(m, args)
    groups = optimizer_groups(m, [proj], args)
    names = {id(p): n for n, p in m.named_parameters()}
    params = [p for g in groups for p in g["params"]]
    assert params and all("lora_" in names.get(id(p), "") for p in params), "only adapters may train"
    assert all(not p.requires_grad for p in proj.parameters()), "projectors are frozen under LoRA"


def test_without_lora_everything_trains_as_before():
    from anulm.multimodal.omni_train import optimizer_groups, setup_lora
    cfg, sd = _base()
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    proj = torch.nn.Linear(4, cfg.hidden_size)
    args = argparse.Namespace(lr=1e-4, proj_lr=1e-3, lora_r=0, lora_alpha=8.0, lora_targets=None)
    setup_lora(m, args)
    groups = optimizer_groups(m, [proj], args)
    assert len(groups) == 2 and groups[1]["lr"] == 1e-3
    assert sum(p.numel() for p in groups[0]["params"]) == sum(p.numel() for p in m.parameters())


def test_a_resume_restores_the_trained_adapters():
    from anulm.multimodal.omni_train import restore_weights, weights_to_save
    cfg, sd = _base()
    m = _adapted(cfg, sd)
    x = _one_step(m, cfg)
    st = weights_to_save(m)
    assert "lora" in st and set(st["model"]) == set(sd)
    fresh = _adapted(cfg, sd)                     # as a resumed run starts: base + zero adapters
    restore_weights(fresh, st)
    with torch.no_grad():
        want, _ = m(x)
        got, _ = fresh(fresh_x := x)
    assert (want - got).abs().max().item() < 1e-5


def test_lora_from_starts_at_the_earlier_run_and_refuses_another_base():
    import pytest

    from anulm.lora import merged_state_dict
    from anulm.multimodal.omni_train import start_adapters_from, weights_to_save
    cfg, sd = _base()
    old = _adapted(cfg, sd)
    x = _one_step(old, cfg)
    st = weights_to_save(old)
    st["model"] = merged_state_dict(old)
    st["model"].update({k: v for k, v in sd.items() if k.endswith("expert_bias")})      # as balance_router keeps it
    new = _adapted(cfg, sd)
    start_adapters_from(new, st)
    plain = AnuLM(cfg).eval()
    plain.load_state_dict(st["model"])
    with torch.no_grad():
        assert torch.allclose(new.eval()(x)[0], plain(x)[0], atol=1e-4)
    other = {k: v + 0.1 if k.endswith("query_key_value.weight") else v for k, v in sd.items()}
    with pytest.raises(SystemExit):
        start_adapters_from(_adapted(cfg, other), st)
    with pytest.raises(SystemExit):
        start_adapters_from(_adapted(cfg, sd), {"model": sd})


def test_a_full_run_resumes_as_before():
    from anulm.multimodal.omni_train import restore_weights, weights_to_save
    cfg, sd = _base()
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    st = weights_to_save(m)
    assert "lora" not in st
    other = AnuLM(cfg)
    restore_weights(other, st)
    assert all(torch.equal(other.state_dict()[k], v) for k, v in sd.items())


def test_under_lora_the_router_bias_stays_where_it_was():
    # The balancer's expert_bias is a buffer: LoRA does not freeze it, and the training loop moved
    # it with the new task mix. Measured on the probe checkpoint: putting the original bias back
    # took chat held-out from 3.3066 to 3.3034 (gate 3.30). Under LoRA only the adapters move.
    from anulm.multimodal.omni_train import balance_router, setup_lora
    cfg, sd = _base()
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    setup_lora(m, argparse.Namespace(lora_r=4, lora_alpha=8.0, lora_targets=None))
    before = {k: v.clone() for k, v in m.named_buffers() if k.endswith("expert_bias")}
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    m.train()
    _, loss = m(x, x)
    loss.backward()
    balance_router(m)
    after = dict(m.named_buffers())
    assert before and all(torch.equal(v, after[k]) for k, v in before.items())


def test_a_full_run_still_balances_its_router():
    from anulm.multimodal.omni_train import balance_router
    cfg, sd = _base()
    m = AnuLM(cfg)
    m.load_state_dict(sd)
    before = {k: v.clone() for k, v in m.named_buffers() if k.endswith("expert_bias")}
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    m.train()
    _, loss = m(x, x)
    loss.backward()
    balance_router(m)
    after = dict(m.named_buffers())
    assert any(not torch.equal(v, after[k]) for k, v in before.items())


def main():
    import traceback
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}")
            print("        " + "".join(traceback.format_exception_only(type(e), e)).rstrip())
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()


def test_best_on_ignores_the_noise_of_other_tasks():
    from anulm.multimodal.omni_train import checkpoint_score
    first = {"words": 0.6, "toolchoice": 0.03}
    early, late = {"words": 0.6, "toolchoice": 0.03}, {"words": 0.3, "toolchoice": 0.06}
    assert checkpoint_score(early, first) < checkpoint_score(late, first)                        # every task: noise near zero wins
    assert checkpoint_score(late, first, ["words"]) == 0.5 < checkpoint_score(early, first, ["words"])
