
import torch
import torch.nn as nn

from transformers import BertConfig, BertModel

from models import (
    Adapter,
    BertLayerWithAdapterBank,
    BertWithAdapterBank
)


# ============================================================
# Test utilities
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def make_small_bert():

    """
    Create a small BERT model for structural testing.

    No pretrained weights or internet connection required.
    """

    config = BertConfig(
        vocab_size=1000,
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=2
    )

    return BertModel(config)


# ============================================================
# Test 1: Adapter initialization
# ============================================================

def test_adapter_initialization():

    print("\nTEST 1: Adapter initialization")

    adapter = Adapter(
        hidden_dim=8,
        bottleneck_dim=4
    )

    x = torch.randn(2, 5, 8)

    output = adapter(x)

    # Zero-initialized up projection means identity initially.
    torch.testing.assert_close(
        output,
        x,
        atol=0,
        rtol=0
    )

    check(
        True,
        "New adapter initially behaves as an identity function."
    )


# ============================================================
# Test 2: Weighted candidate mixing
# ============================================================

class IdentityLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, x, *args, **kwargs):
        return x


def test_weighted_mixing():

    print("\nTEST 2: Weighted candidate mixing")

    layer = BertLayerWithAdapterBank(
        bert_layer=IdentityLayer(),
        hidden_dim=4,
        bottleneck_dim=2
    )

    layer.add_adapter("1")
    layer.add_adapter("2")

    # Give the adapters non-zero transformations.
    with torch.no_grad():

        for adapter in layer.adapters.values():

            adapter.down_project.weight.fill_(0.1)
            adapter.down_project.bias.fill_(0.2)

            adapter.up_project.weight.fill_(0.15)
            adapter.up_project.bias.fill_(0.1)

    candidates = ["0", "1", "2"]

    layer.set_search_candidates(
        candidate_ids=candidates,
        new_adapter_id="2",
        logits_trainable=True
    )

    x = torch.randn(2, 3, 4)

    # Obtain actual mixing weights.
    weights = layer.get_mixing_weights()

    check(
        torch.all(weights >= 0).item(),
        "All mixing weights are non-negative."
    )

    torch.testing.assert_close(
        weights.sum(),
        torch.tensor(1.0, device=weights.device),
        atol=1e-6,
        rtol=1e-6
    )

    check(
        True,
        "Mixing weights sum to one."
    )

    # Calculate the expected weighted output manually.
    expected = torch.zeros_like(x)

    for i, adapter_id in enumerate(candidates):

        if adapter_id == "0":
            candidate_output = x
        else:
            candidate_output = layer.adapters[adapter_id](x)

        expected += weights[i] * candidate_output

    actual = layer(x)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-6
    )

    check(
        True,
        "Search mode produces the correct weighted mixture."
    )

    # Confirm the mixing logits receive gradients.
    actual.sum().backward()

    check(
        layer.ita.grad is not None,
        "Mixing logits receive gradients during architecture search."
    )

    check(
        layer.adapters["2"].up_project.weight.grad is not None,
        "New adapter receives gradients during architecture search."
    )

    check(
        layer.adapters["1"].up_project.weight.grad is None,
        "Old adapter remains frozen during architecture search."
    )


# ============================================================
# Test 3: Discrete route execution
# ============================================================

def test_discrete_route():

    print("\nTEST 3: Discrete route execution")

    layer = BertLayerWithAdapterBank(
        bert_layer=IdentityLayer(),
        hidden_dim=4,
        bottleneck_dim=2
    )

    layer.add_adapter("1")
    layer.add_adapter("2")

    # Make both adapters non-identity.
    with torch.no_grad():

        for adapter in layer.adapters.values():

            adapter.down_project.weight.fill_(0.2)
            adapter.down_project.bias.fill_(0.1)

            adapter.up_project.weight.fill_(0.3)
            adapter.up_project.bias.fill_(0.1)

    layer.set_search_candidates(
        candidate_ids=["0", "1", "2"],
        new_adapter_id="2",
        logits_trainable=True
    )

    x = torch.randn(2, 3, 4)

    # Select adapter 2.
    layer.set_route("2")

    actual = layer(x)

    expected = layer.adapters["2"](x)

    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0
    )

    check(
        True,
        "Route mode uses only the selected adapter."
    )

    # Select empty adapter.
    layer.set_route("0")

    actual_empty = layer(x)

    torch.testing.assert_close(
        actual_empty,
        x,
        atol=0,
        rtol=0
    )

    check(
        True,
        "Empty adapter route behaves as an identity transformation."
    )


# ============================================================
# Test 4: Adapter independence across layers
# ============================================================

def test_adapter_independence():

    print("\nTEST 4: Adapter independence")

    model = BertWithAdapterBank(
        bert_model=make_small_bert(),
        bottleneck_dim=8
    )

    model.add_adapter("1")

    adapter_layer_0 = model.get_adapter(0, "1")
    adapter_layer_1 = model.get_adapter(1, "1")

    check(
        adapter_layer_0 is not adapter_layer_1,
        "Adapters in different layers are distinct objects."
    )

    param_0 = adapter_layer_0.down_project.weight
    param_1 = adapter_layer_1.down_project.weight

    check(
        param_0.data_ptr() != param_1.data_ptr(),
        "Adapters in different layers do not share parameter storage."
    )

    original_layer_1 = param_1.detach().clone()

    # Modify only layer 0's adapter.
    with torch.no_grad():
        param_0.add_(1.0)

    torch.testing.assert_close(
        param_1,
        original_layer_1
    )

    check(
        True,
        "Modifying one layer's adapter does not modify another layer's adapter."
    )


# ============================================================
# Test 5: Candidate selection
# ============================================================

def test_route_selection():

    print("\nTEST 5: Route selection")

    model = BertWithAdapterBank(
        bert_model=make_small_bert(),
        bottleneck_dim=8
    )

    model.add_adapter("1")
    model.add_adapter("2")

    candidates = [
        ["0", "1", "2"],
        ["0", "1", "2"],
        ["0", "1", "2"]
    ]

    model.set_search_candidates(
        candidates_by_layer=candidates,
        new_adapter_id="2",
        logits_trainable=True
    )

    # Set deliberately different logits in each layer.
    with torch.no_grad():

        model.bert.encoder.layer[0].ita.copy_(
            torch.tensor([0.0, 3.0, 1.0])
        )

        model.bert.encoder.layer[1].ita.copy_(
            torch.tensor([3.0, 1.0, 0.0])
        )

        model.bert.encoder.layer[2].ita.copy_(
            torch.tensor([0.0, 1.0, 3.0])
        )

    route = model.select_route()

    expected_route = ["1", "0", "2"]

    check(
        route == expected_route,
        f"Route selection is correct: {route}"
    )

    model.set_route(route)

    for layer, selected_id in zip(
        model.iter_layers(),
        expected_route
    ):

        check(
            layer.mode == "route"
            and layer.selected_adapter_id == selected_id,
            f"Layer selected adapter {selected_id}."
        )


# ============================================================
# Test 6: Full BERT forward pass in search mode
# ============================================================

def test_full_model_search():

    print("\nTEST 6: Full BERT search-mode forward pass")

    model = BertWithAdapterBank(
        bert_model=make_small_bert(),
        bottleneck_dim=8
    )

    model.freeze_backbone()

    model.add_adapter("1")
    model.add_task_head("imdb")

    model.set_search_candidates(
        candidates_by_layer=[
            ["0", "1"],
            ["0", "1"],
            ["0", "1"]
        ],
        new_adapter_id="1",
        logits_trainable=True
    )

    model.set_active_task("imdb")

    input_ids = torch.randint(0, 1000, (2, 16))
    attention_mask = torch.ones_like(input_ids)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    check(
        logits.shape == (2, 2),
        f"Search mode returns correct classification shape: {tuple(logits.shape)}"
    )

    check(
        torch.isfinite(logits).all().item(),
        "Search-mode logits contain no NaN or Inf values."
    )

    # Backpropagate a simple loss.
    loss = logits.sum()
    loss.backward()

    check(
        model.bert.encoder.layer[0].ita.grad is not None,
        "Full-model search allows mixing-logit gradients."
    )


# ============================================================
# Test 7: Full BERT route-mode forward pass
# ============================================================

def test_full_model_route():

    print("\nTEST 7: Full BERT route-mode forward pass")

    model = BertWithAdapterBank(
        bert_model=make_small_bert(),
        bottleneck_dim=8
    )

    model.freeze_backbone()

    model.add_adapter("1")
    model.add_task_head("imdb")

    model.add_task_head("sst2")

    model.set_search_candidates(
        candidates_by_layer=[
            ["0", "1"],
            ["0", "1"],
            ["0", "1"]
        ],
        new_adapter_id="1",
        logits_trainable=True
    )

    route = ["1", "0", "1"]

    model.configure_finetuning(
        route=route,
        active_task_id="sst2"
    )

    input_ids = torch.randint(0, 1000, (2, 16))
    attention_mask = torch.ones_like(input_ids)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    check(
        logits.shape == (2, 2),
        "Route mode returns two classification logits."
    )

    check(
        torch.isfinite(logits).all().item(),
        "Route-mode logits contain no NaN or Inf values."
    )

    # Check selected and unselected adapter trainability.
    for layer_index, layer in enumerate(model.iter_layers()):

        selected_id = route[layer_index]

        for adapter_id, adapter in layer.adapters.items():

            expected_trainable = adapter_id == selected_id

            for param in adapter.parameters():

                check(
                    param.requires_grad == expected_trainable,
                    f"Layer {layer_index}, adapter {adapter_id}: "
                    f"trainable={expected_trainable}."
                )

    # Only the active task head should be trainable.
    check(
        all(
            p.requires_grad
            for p in model.classifier_heads["sst2"].parameters()
        ),
        "Current task's classifier head is trainable."
    )

    check(
        not any(
            p.requires_grad
            for p in model.classifier_heads["imdb"].parameters()
        ),
        "Previous task's classifier head is frozen."
    )


# ============================================================
# Test 8: SI state and selected-adapter penalty
# ============================================================

def test_si_interface():

    print("\nTEST 8: SI interface")

    model = BertWithAdapterBank(
        bert_model=make_small_bert(),
        bottleneck_dim=8
    )

    model.add_adapter("1")
    model.add_adapter("2")

    route = ["1", "2", "1"]

    # Start SI tracking for the selected route.
    model.si_begin_task(route)

    # Verify SI buffers exist and are initialized.
    adapter = model.get_adapter(0, "1")

    for name, param in adapter.named_parameters():

        key = adapter._si_names[name]

        importance = getattr(
            adapter, f"_si_importance_{key}"
        )

        omega = getattr(
            adapter, f"_si_omega_{key}"
        )

        check(
            torch.count_nonzero(importance).item() == 0,
            f"{name}: initial importance is zero."
        )

        check(
            torch.count_nonzero(omega).item() == 0,
            f"{name}: task-local omega is zero."
        )

    # Perturb selected adapters to produce a non-zero penalty
    # after setting their reference parameters.
    model.si_consolidate(route, xi=5e-8)

    # Create a known importance state for one adapter.
    with torch.no_grad():

        key = adapter._si_names["up_project.weight"]

        getattr(
            adapter, f"_si_importance_{key}"
        ).fill_(1.0)

        adapter.up_project.weight.add_(0.1)

    # SI penalty should now be positive.
    penalty = adapter.si_penalty()

    check(
        penalty.item() > 0,
        "Moving an important parameter away from its reference creates a positive SI penalty."
    )

    # Only the specified old adapters contribute.
    penalty_selected = model.si_penalty(
        old_adapter_ids_by_layer=[
            ["1"],
            [],
            ["1"]
        ]
    )

    check(
        penalty_selected.item() > 0,
        "Model-level SI penalty includes selected old adapters."
    )

    penalty_empty = model.si_penalty(
        old_adapter_ids_by_layer=[
            [],
            [],
            []
        ]
    )

    check(
        penalty_empty.item() == 0,
        "Model-level SI penalty excludes adapters not specified as old candidates."
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("SAFM-INSPIRED ADAPTER BANK TESTS")
    print("=" * 65)

    torch.manual_seed(42)

    tests = [
        test_adapter_initialization,
        test_weighted_mixing,
        test_discrete_route,
        test_adapter_independence,
        test_route_selection,
        test_full_model_search,
        test_full_model_route,
        test_si_interface
    ]

    for test in tests:
        test()

    print("\n" + "=" * 65)
    print("ALL TESTS PASSED")
    print("=" * 65)
