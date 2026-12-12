"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from contextlib import nullcontext
from pathlib import Path
import copy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT
from train import make_targets, train_step

torch.set_num_threads(2)


def test_future_tokens_do_not_change_past_logits():
    """Causal masking: logits at position i may depend only on tokens 0..i.

    For every cut point k = 1..T-1: changing tokens from position k onward must
    leave logits at positions < k exactly unchanged, while logits from k onward
    should change (so the test cannot pass merely because the model ignores its
    input). Any leak "position i sees a later position j" is caught by the cut
    k = i + 1, so looping over all k covers every pair of positions.
    """
    torch.manual_seed(0)
    T = 8
    model = GPT(Config(vocab_size=32, context=T, layers=2, heads=2, width=16)).eval()
    ids = torch.randint(32, (2, T))

    with torch.no_grad():
        before, _ = model(ids)
        for k in range(1, T):
            changed = ids.clone()
            changed[:, k:] = (changed[:, k:] + 1) % 32  # every token from k on is different
            after, _ = model(changed)

            assert torch.allclose(before[:, :k], after[:, :k], atol=1e-6), \
                f"cut k={k}: earlier positions changed when only later tokens changed: future leaks into the past"
            assert not torch.allclose(before[:, k:], after[:, k:], atol=1e-6), \
                f"cut k={k}: later positions did not react to their own tokens"


def test_targets_are_next_tokens_in_order():
    """Target alignment: each input position predicts the token right after it.

    For a window [w0 .. wT], inputs are [w0 .. w(T-1)] and targets [w1 .. wT].
    Random token IDs (not arange) so a reversed or shuffled split is detected.
    """
    torch.manual_seed(0)
    windows = torch.randint(1000, (3, 9))
    x, y = make_targets(windows)

    assert torch.equal(x, windows[:, :-1])
    assert torch.equal(y, windows[:, 1:])
    # The target at position t is the input at position t+1: shifted by exactly one.
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert x.dtype == y.dtype == windows.dtype and x.device == y.device == windows.device

    # Smallest valid window: one input and its one target.
    x1, y1 = make_targets(torch.tensor([[7, 9]]))
    assert x1.tolist() == [[7]] and y1.tolist() == [[9]]


def test_train_step_returns_unclipped_norm_and_applies_clipped_update():
    """Optimizer update: grad_norm is the norm *before* clipping, and the
    parameters move by exactly the clipped gradient.

    With plain SGD (lr, no momentum) the expected update is
    p_new = p - lr * g * min(1, 1 / ||g||), where g is computed on a copy of the model.
    Larger initial weights make ||g|| > 1, so clipping is actually exercised.
    """
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(10.0)
    x, y = make_targets(torch.randint(32, (2, 9)))

    # Reference gradient and loss on an identical copy.
    reference = copy.deepcopy(model)
    reference.train()
    _, ref_loss = reference(x, y)
    ref_loss.backward()
    grads = [p.grad.detach().clone() for p in reference.parameters()]
    norm = torch.sqrt(sum(g.square().sum() for g in grads)).item()
    assert norm > 1.0, "test setup: gradient norm must exceed the clip threshold"

    old = [p.detach().clone() for p in model.parameters()]
    lr = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())

    assert isinstance(loss, float) and isinstance(grad_norm, float)
    assert abs(loss - ref_loss.item()) < 1e-5, "loss must be from the forward pass before the update"
    assert abs(grad_norm - norm) < 1e-3 * norm, "grad_norm must be the norm before clipping"

    scale = 1.0 / (norm + 1e-6)  # the factor clip_grad_norm_ applies with max_norm=1.0
    for p_old, p_new, g in zip(old, model.parameters(), grads):
        assert torch.allclose(p_new.detach(), p_old - lr * scale * g, atol=1e-5), \
            "parameters were not updated by the clipped gradient"


def test_separate_output_weights_ablation():
    """Modification: separate (untied) output projection vs. tied baseline.

    With the same seed, every shared weight must start identical to the tied
    model; the only difference is one extra [vocab, width] matrix. Training the
    separate model must update the output matrix and leave it independent of
    the embedding (no hidden tying).
    """
    kwargs = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)
    torch.manual_seed(0)
    tied = GPT(Config(**kwargs))
    torch.manual_seed(0)
    separate = GPT(Config(**kwargs, output_weights="separate"))

    # Default stays tied: no extra parameters, logits use the embedding matrix.
    assert tied.output is None and Config(vocab_size=32).output_weights == "tied"
    # Exactly one extra matrix of vocab x width parameters.
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(separate) - count(tied) == 32 * 16
    # Every shared weight starts identical to the baseline (init not shifted).
    tied_state = tied.state_dict()
    for name, value in separate.state_dict().items():
        if name != "output.weight":
            assert torch.equal(value, tied_state[name]), f"{name} differs from baseline init"
    # The new matrix is its own tensor, not the embedding.
    assert separate.output.weight.data_ptr() != separate.embedding.weight.data_ptr()
    assert not torch.equal(separate.output.weight, separate.embedding.weight)

    # Logits come from the separate matrix: changing it changes the logits.
    ids = torch.randint(32, (2, 8))
    with torch.no_grad():
        before, _ = separate(ids)
        separate.output.weight.mul_(2.0)
        after, _ = separate(ids)
    assert torch.allclose(after, 2.0 * before, atol=1e-5)

    # One update changes the output matrix and the embedding independently.
    embedding_before = separate.embedding.weight.detach().clone()
    output_before = separate.output.weight.detach().clone()
    x, y = make_targets(torch.randint(32, (2, 9)))
    optimizer = torch.optim.SGD(separate.parameters(), lr=0.1)
    train_step(separate, optimizer, x, y, nullcontext())
    output_delta = separate.output.weight.detach() - output_before
    embedding_delta = separate.embedding.weight.detach() - embedding_before
    assert output_delta.abs().sum() > 0 and embedding_delta.abs().sum() > 0
    assert not torch.allclose(output_delta, embedding_delta)
