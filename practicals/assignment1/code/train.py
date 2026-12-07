"""Implement target construction and one optimizer update, then run the trainer."""
import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError(f"windows must be [B, T+1] with T >= 1, got {tuple(windows.shape)}")
    # Position t sees tokens 0..t and must predict token t+1.
    x = windows[:, :-1].contiguous()
    y = windows[:, 1:].contiguous()
    return x, y


def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    # 1. Training mode, clear old gradients
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # 2. Forward pass under the supplied precision (autocast or nullcontext)
    with precision_context:
        _, loss = model(x, y)

    # 3. Reject a nonfinite loss, then backpropagate
    if not torch.isfinite(loss):
        raise FloatingPointError(f"nonfinite loss: {loss.item()}")
    loss.backward()

    # 4. Clip to total norm 1.0; the returned value is the norm before clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError(f"nonfinite gradient norm: {grad_norm.item()}")

    # 5. Update the weights
    optimizer.step()

    # 6. Return Python floats
    return loss.item(), grad_norm.item()


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
