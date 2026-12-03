"""
Standalone tests for Synaptic Intelligence (SI) integrated into adapters.

Run:
    python test_si_adapter.py

Requirements:
    pip install torch

The tests cover:
1. Forward-pass equivalence with the original adapter.
2. Zero initial SI penalty.
3. SI path-integral accumulation after optimizer updates.
4. Consolidation and non-negative importance.
5. Positive SI penalty when important parameters move away from their reference.
6. SI-state persistence through state_dict save/load.
"""

import copy
import tempfile
from pathlib import Path

import torch
import torch.nn as nn


# ------------------------------------------------------------
# Original adapter, retained as a reference for equivalence.
# ------------------------------------------------------------

class OriginalAdapter(nn.Module):

    def __init__(self, hidden_dim=32, bottleneck_dim=8):
        super().__init__()

        self.down_project = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(bottleneck_dim, hidden_dim)

        nn.init.zeros_(self.up_project.weight)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, x):
        return x + self.up_project(
            self.activation(
                self.down_project(x)
            )
        )


# ------------------------------------------------------------
# SI-enabled adapter.
# ------------------------------------------------------------

class SIAdapter(nn.Module):

    def __init__(self, hidden_dim=32, bottleneck_dim=8):
        super().__init__()

        self.down_project = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(bottleneck_dim, hidden_dim)

        nn.init.zeros_(self.up_project.weight)
        nn.init.zeros_(self.up_project.bias)

        self._si_names = {}

        for name, param in self.named_parameters():
            key = name.replace(".", "__")
            self._si_names[name] = key

            self.register_buffer(
                f"_si_omega_{key}",
                torch.zeros_like(param)
            )
            self.register_buffer(
                f"_si_importance_{key}",
                torch.zeros_like(param)
            )
            self.register_buffer(
                f"_si_previous_{key}",
                param.detach().clone()
            )
            self.register_buffer(
                f"_si_task_start_{key}",
                param.detach().clone()
            )
            self.register_buffer(
                f"_si_reference_{key}",
                param.detach().clone()
            )

    def forward(self, x):
        return x + self.up_project(
            self.activation(
                self.down_project(x)
            )
        )

    def si_begin_task(self):
        """Start tracking a new task without erasing prior importance."""
        with torch.no_grad():
            for name, param in self.named_parameters():
                key = self._si_names[name]

                getattr(self, f"_si_omega_{key}").zero_()
                getattr(self, f"_si_previous_{key}").copy_(param.detach())
                getattr(self, f"_si_task_start_{key}").copy_(param.detach())

    def si_accumulate_step(self):
        """
        Accumulate -gradient * parameter_change.

        Call immediately after optimizer.step(), before gradients are cleared.
        """
        with torch.no_grad():
            for name, param in self.named_parameters():
                key = self._si_names[name]

                omega = getattr(self, f"_si_omega_{key}")
                previous = getattr(self, f"_si_previous_{key}")
                current = param.detach()

                if param.grad is not None:
                    delta = current - previous
                    omega.add_(-param.grad.detach() * delta)

                # Keep the snapshot current even if this parameter had no grad.
                previous.copy_(current)

    def si_penalty(self):
        """Return 0.5 * sum(importance * (parameter - reference)^2)."""
        first_param = next(self.parameters())
        penalty = torch.zeros((), device=first_param.device)

        for name, param in self.named_parameters():
            key = self._si_names[name]
            importance = getattr(self, f"_si_importance_{key}")
            reference = getattr(self, f"_si_reference_{key}")

            penalty = penalty + (
                importance * (param - reference).pow(2)
            ).sum()

        return 0.5 * penalty

    def si_consolidate(self, xi=0.1):
        """Add current-task importance and update the reference parameters."""
        if xi <= 0:
            raise ValueError("xi must be strictly positive.")

        with torch.no_grad():
            for name, param in self.named_parameters():
                key = self._si_names[name]

                omega = getattr(self, f"_si_omega_{key}")
                importance = getattr(self, f"_si_importance_{key}")
                task_start = getattr(self, f"_si_task_start_{key}")
                reference = getattr(self, f"_si_reference_{key}")

                current = param.detach()
                total_change = current - task_start

                new_importance = omega / (
                    total_change.pow(2) + xi
                )

                importance.add_(new_importance.clamp(min=0.0))
                reference.copy_(current)


# ------------------------------------------------------------
# Test helpers.
# ------------------------------------------------------------

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def tensors_differ(a, b, atol=1e-12):
    return any(
        not torch.allclose(x, y, atol=atol, rtol=0)
        for x, y in zip(a, b)
    )


def get_si_buffers(adapter, kind):
    """Return SI buffers of a given kind, e.g. 'omega' or 'importance'."""
    result = []
    for name, _ in adapter.named_parameters():
        key = adapter._si_names[name]
        result.append(getattr(adapter, f"_si_{kind}_{key}"))
    return result


# ------------------------------------------------------------
# Tests.
# ------------------------------------------------------------

def test_forward_equivalence():
    torch.manual_seed(7)

    original = OriginalAdapter()
    si_adapter = SIAdapter()

    # Copy identical trainable adapter weights.
    si_adapter.load_state_dict(
        {
            key: value
            for key, value in original.state_dict().items()
            if key in si_adapter.state_dict()
        },
        strict=False
    )

    x = torch.randn(4, 11, 32)

    original_output = original(x)
    si_output = si_adapter(x)

    check(
        torch.equal(original_output, si_output),
        "SI adapter forward pass is identical to the original adapter"
    )


def test_initial_penalty_is_zero():
    torch.manual_seed(11)
    adapter = SIAdapter()

    penalty = adapter.si_penalty()

    check(
        torch.isclose(penalty, torch.tensor(0.0)),
        "Initial SI penalty is zero"
    )


def train_one_synthetic_task(adapter, steps=12):
    """
    Train the adapter on a deterministic synthetic reconstruction target.
    The objective is deliberately nontrivial so adapter parameters move.
    """
    torch.manual_seed(123)

    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.03)

    inputs = torch.randn(16, 5, 32)
    target = inputs + 0.15 * torch.tanh(inputs * 1.7)

    adapter.si_begin_task()

    for _ in range(steps):
        optimizer.zero_grad()

        prediction = adapter(inputs)
        loss = nn.functional.mse_loss(prediction, target)

        loss.backward()
        optimizer.step()

        # Must happen after step and before the next zero_grad.
        adapter.si_accumulate_step()

    return loss.detach()


def test_path_integral_accumulates():
    torch.manual_seed(13)
    adapter = SIAdapter()

    train_one_synthetic_task(adapter)

    omega_buffers = get_si_buffers(adapter, "omega")

    check(
        any(torch.count_nonzero(buf).item() > 0 for buf in omega_buffers),
        "SI path-integral (omega) changes during optimizer updates"
    )


def test_consolidation_and_importance():
    torch.manual_seed(17)
    adapter = SIAdapter()

    train_one_synthetic_task(adapter)

    parameters_before_consolidation = [
        p.detach().clone() for p in adapter.parameters()
    ]

    adapter.si_consolidate(xi=0.1)

    importance_buffers = get_si_buffers(adapter, "importance")
    reference_buffers = get_si_buffers(adapter, "reference")

    check(
        all(torch.all(buf >= 0).item() for buf in importance_buffers),
        "Consolidated SI importance values are all non-negative"
    )

    check(
        any(torch.count_nonzero(buf).item() > 0 for buf in importance_buffers),
        "Consolidation produces nonzero importance for at least some parameters"
    )

    check(
        all(
            torch.equal(ref, param)
            for ref, param in zip(reference_buffers, parameters_before_consolidation)
        ),
        "Consolidation updates reference parameters to task-end values"
    )


def test_penalty_after_reference_drift():
    torch.manual_seed(19)
    adapter = SIAdapter()

    train_one_synthetic_task(adapter)
    adapter.si_consolidate(xi=0.1)

    penalty_at_reference = adapter.si_penalty().detach()

    # Deliberately move a parameter with nonzero importance.
    importance_buffers = get_si_buffers(adapter, "importance")
    parameters = list(adapter.parameters())

    selected_index = None
    for index, importance in enumerate(importance_buffers):
        if torch.count_nonzero(importance).item() > 0:
            selected_index = index
            break

    if selected_index is None:
        raise AssertionError("No nonzero importance found; cannot test SI penalty.")

    with torch.no_grad():
        parameters[selected_index].add_(0.05)

    penalty_after_drift = adapter.si_penalty().detach()

    check(
        torch.isclose(penalty_at_reference, torch.tensor(0.0)),
        "SI penalty is zero when parameters equal their consolidated references"
    )

    check(
        penalty_after_drift.item() > 0,
        "SI penalty becomes positive when an important parameter moves away from its reference"
    )


def test_new_task_resets_only_task_local_state():
    torch.manual_seed(23)
    adapter = SIAdapter()

    train_one_synthetic_task(adapter)
    adapter.si_consolidate(xi=0.1)

    importance_before = [
        buf.clone() for buf in get_si_buffers(adapter, "importance")
    ]
    reference_before = [
        buf.clone() for buf in get_si_buffers(adapter, "reference")
    ]

    adapter.si_begin_task()

    importance_after = get_si_buffers(adapter, "importance")
    reference_after = get_si_buffers(adapter, "reference")
    omega_after = get_si_buffers(adapter, "omega")

    check(
        all(torch.equal(a, b) for a, b in zip(importance_before, importance_after)),
        "Starting a new task preserves cumulative importance"
    )

    check(
        all(torch.equal(a, b) for a, b in zip(reference_before, reference_after)),
        "Starting a new task preserves reference parameters"
    )

    check(
        all(torch.count_nonzero(buf).item() == 0 for buf in omega_after),
        "Starting a new task resets the task-local path integral"
    )


def test_state_dict_persistence():
    torch.manual_seed(29)
    adapter = SIAdapter()

    train_one_synthetic_task(adapter)
    adapter.si_consolidate(xi=0.1)

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "si_adapter_state.pt"
        torch.save(adapter.state_dict(), checkpoint_path)

        restored = SIAdapter()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        restored.load_state_dict(state)

    original_state = adapter.state_dict()
    restored_state = restored.state_dict()

    check(
        original_state.keys() == restored_state.keys(),
        "Saved and restored state_dict contain the same keys"
    )

    check(
        all(
            torch.equal(original_state[key], restored_state[key])
            for key in original_state
        ),
        "All adapter weights and SI buffers survive state_dict save/load"
    )

    check(
        torch.equal(adapter.si_penalty(), restored.si_penalty()),
        "Restored adapter computes the same SI penalty"
    )


def main():
    print("=" * 64)
    print("SI-ENABLED ADAPTER TEST SUITE")
    print("=" * 64)

    test_forward_equivalence()
    test_initial_penalty_is_zero()
    test_path_integral_accumulates()
    test_consolidation_and_importance()
    test_penalty_after_reference_drift()
    test_new_task_resets_only_task_local_state()
    test_state_dict_persistence()

    print("=" * 64)
    print("ALL SI ADAPTER TESTS PASSED")
    print("=" * 64)


if __name__ == "__main__":
    main()
