"""The deduplicated GRPO paths are the same computation as the per-completion ones (§31): group_logprobs gives every
completion the log-probabilities completion_logprobs gives it and the same LoRA gradient; sample_shared decodes greedily
exactly as generate does; update's two paths agree on the loss, the KL and the gradient; sampled groups are well formed."""

from __future__ import annotations

import argparse

import pytest

import train_grpo as tg

torch = pytest.importorskip("torch")


class Enc(dict):
    def to(self, dev):
        return Enc({k: v.to(dev) for k, v in self.items()})


class Tok:
    """Letters a..z are tokens 1..26; eos 27, pad 28 (the tiny model's vocab is 64); left padding, as the trainer's."""

    eos_token_id, pad_token_id, padding_side = 27, 28, "left"

    @staticmethod
    def encode(s: str) -> list[int]:
        return [ord(c) - 96 for c in s]

    def __call__(self, text, return_tensors=None, padding=False, add_special_tokens=False):
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        seqs = [self.encode(t) for t in text]
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s) :] = torch.tensor(s)
            att[i, n - len(s) :] = 1
        return Enc(input_ids=ids, attention_mask=att)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(96 + t) if 1 <= t <= 26 else ("<eos>" if t == self.eos_token_id else "") for t in ids)


@pytest.fixture(scope="module")
def policy():
    """A tiny Olmo2 in fp32 with a LoRA whose B matrices are non-zero, so the adapter changes the policy."""
    from peft import LoraConfig, get_peft_model
    from transformers import Olmo2Config, Olmo2ForCausalLM

    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64)  # fmt: skip
    model = Olmo2ForCausalLM(cfg)
    model.config.use_cache = False
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])  # fmt: skip
    model = get_peft_model(model, lora)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.1)
    model.eval()
    return model, Tok()


PROMPTS = ["abc", "defgh", "ij"]
COMPS = [[[3, 5, 27], [4, 27]], [[1, 27], [2, 2, 2, 27]], [[27], [6, 7, 27]]]
ADV = [1.0, -1.0, 0.5, -0.5, 1.0, -1.0]


def _grads(params):
    return torch.cat([p.grad.flatten().clone() for p in params if p.grad is not None])


def test_grouped_logprobs_equal_the_per_completion_ones_and_their_gradient(policy):
    model, tok = policy
    flat = [c for cs in COMPS for c in cs]
    ids, att, pos, cmask, lc = tg.build_batch(tok, [p for p in PROMPTS for _ in range(2)], flat, "cpu")
    lp_old = tg.completion_logprobs(model, ids, att, pos, lc)
    lp_new, cmask_new, lc_new = tg.group_logprobs(model, tok, PROMPTS, COMPS, "cpu")
    assert lc_new == lc and torch.equal(cmask_new, cmask)
    assert torch.allclose(lp_old * cmask, lp_new * cmask, atol=1e-4), (lp_old - lp_new).abs().max()
    with torch.no_grad(), model.disable_adapter():
        ref_old = tg.completion_logprobs(model, ids, att, pos, lc)
        ref_new, _, _ = tg.group_logprobs(model, tok, PROMPTS, COMPS, "cpu")
    assert torch.allclose(ref_old * cmask, ref_new * cmask, atol=1e-4)
    assert not torch.allclose(ref_old * cmask, lp_old * cmask, atol=1e-3)  # the adapter is not a no-op
    params = [p for p in model.parameters() if p.requires_grad]
    adv = torch.tensor(ADV)
    model.zero_grad(set_to_none=True)
    loss_old, kl_old = tg.grpo_loss(lp_old, ref_old, cmask, adv, 0.04)
    loss_old.backward()
    g_old = _grads(params)
    model.zero_grad(set_to_none=True)
    loss_new, kl_new = tg.grpo_loss(lp_new, ref_new, cmask_new, adv, 0.04)
    loss_new.backward()
    g_new = _grads(params)
    assert loss_new.item() == pytest.approx(loss_old.item(), abs=1e-5) and kl_new.item() == pytest.approx(kl_old.item(), abs=1e-5)
    assert g_old.norm() > 0 and torch.allclose(g_old, g_new, rtol=1e-3, atol=1e-6), (g_old - g_new).abs().max()


def test_the_shared_prefill_decodes_greedily_as_generate_does(policy):
    model, tok = policy
    old = tg.sample(model, tok, PROMPTS, 1, 1.0, 5, chunk=2, greedy=True)
    new = tg.sample_shared(model, tok, PROMPTS, 1, 1.0, 5, chunk=2, greedy=True)
    assert new == old and all(len(c[0]) >= 1 for c in new)
    one = tg.sample_shared(model, tok, PROMPTS, 1, 1.0, 5, chunk=3, greedy=True)  # the chunking does not matter
    assert one == old


def test_sampled_groups_are_well_formed(policy):
    model, tok = policy
    torch.manual_seed(3)
    out = tg.sample_shared(model, tok, PROMPTS, 4, 1.0, 5, chunk=3)
    assert len(out) == 3 and all(len(g) == 4 for g in out)
    for g in out:
        for c in g:
            assert 1 <= len(c) <= 5 and tok.pad_token_id not in c  # a sampled pad id is dropped, as sample() drops it
            assert tok.eos_token_id not in c[:-1]  # nothing after the end-of-text
    assert len({tuple(c) for g in out for c in g}) > 1  # the groups are not all one string at temperature 1 on a random model


def test_update_agrees_between_the_two_paths(policy):
    model, tok = policy
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    rows = [{"prompt": p, "category": "pair2", "kind": "x8:elslot" if i else "x8:slot"} for i, p in enumerate(PROMPTS)]
    ro = {"comps": COMPS, "flat_rows": [r for r in rows for _ in range(2)], "flat_comps": [c for cs in COMPS for c in cs],
          "R": [1, 0, 1, 0, 1, 0], "A": ADV, "signal": 1.0}  # fmt: skip
    base = dict(group=2, kl=0.04, clip=0.2, max_grad_norm=10.0, temperature=1.0, max_new=5, gen_chunk=2)
    u_old = tg.update(model, tok, opt, params, rows, ro, argparse.Namespace(**base, micro=4, grouped_logprobs=False), step=False)
    g_old = _grads(params)
    u_new = tg.update(model, tok, opt, params, rows, ro, argparse.Namespace(**base, micro=4, grouped_logprobs=True), step=False)
    g_new = _grads(params)
    for k in ("loss", "kl", "grad_norm"):
        assert u_new[k] == pytest.approx(u_old[k], rel=1e-4, abs=1e-6), k
    assert torch.allclose(g_old, g_new, rtol=1e-3, atol=1e-6)
    assert u_new["t_ref"] >= 0 and u_new["t_pol"] >= 0
    assert tg.form(rows[0]) == "raman" and tg.form(rows[1]) == "libs"


def test_a_replica_syncs_to_the_policy_and_reports_a_lag():
    r = tg.Replica.__new__(tg.Replica)  # the sync alone: no model is loaded
    policy = [torch.nn.Parameter(torch.randn(3, 4)), torch.nn.Parameter(torch.randn(2))]
    r.params = [torch.zeros(3, 4), torch.zeros(2)]
    assert r.max_diff(policy) > 0
    r.sync(policy)
    assert r.max_diff(policy) == 0.0 and all(torch.equal(a.detach(), b) for a, b in zip(policy, r.params))
    with torch.no_grad():
        policy[0].add_(0.5)  # an optimizer step the copy has not had
    assert abs(r.max_diff(policy) - 0.5) < 1e-6
    with pytest.raises(AssertionError):
        r.sync(policy[:1])
