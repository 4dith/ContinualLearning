import torch
import torch.nn as nn
from transformers import BertModel


class Adapter(nn.Module):

    def __init__(self, hidden_dim=768, bottleneck_dim=64):

        super().__init__()

        self.down_project = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(bottleneck_dim, hidden_dim)

        # Initially, the adapter behaves like an identity function.
        nn.init.zeros_(self.up_project.weight)
        nn.init.zeros_(self.up_project.bias)

        # --------------------------------------------------
        # Synaptic Intelligence state
        # --------------------------------------------------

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

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    def forward(self, x):

        return x + self.up_project(
            self.activation(
                self.down_project(x)
            )
        )

    # --------------------------------------------------
    # SI task management
    # --------------------------------------------------

    def si_begin_task(self):

        with torch.no_grad():

            for name, param in self.named_parameters():

                key = self._si_names[name]

                getattr(self, f"_si_omega_{key}").zero_()

                getattr(self, f"_si_previous_{key}").copy_(
                    param.detach()
                )

                getattr(self, f"_si_task_start_{key}").copy_(
                    param.detach()
                )

    
    def si_accumulate_step(self, ce_gradients):

        """
        Accumulate SI statistics using unclipped CE-only gradients.

        Call immediately after optimizer.step().

        Args:
            ce_gradients: Dictionary mapping parameter names to
                        their saved CE-only gradients.
        """

        with torch.no_grad():

            for name, param in self.named_parameters():

                key = self._si_names[name]

                omega = getattr(self, f"_si_omega_{key}")
                previous = getattr(self, f"_si_previous_{key}")

                current = param.detach()

                gradient = ce_gradients.get(name)

                if gradient is not None:

                    delta = current - previous

                    omega.add_(
                        -gradient * delta
                    )

                previous.copy_(current)


    def si_penalty(self):

        penalty = torch.zeros(
            (),
            device=next(self.parameters()).device
        )

        for name, param in self.named_parameters():

            key = self._si_names[name]

            importance = getattr(
                self, f"_si_importance_{key}"
            )

            reference = getattr(
                self, f"_si_reference_{key}"
            )

            penalty = penalty + (
                importance * (param - reference).pow(2)
            ).sum()

        return 0.5 * penalty

    def si_consolidate(self, xi=0.1):

        if xi <= 0:
            raise ValueError("xi must be strictly positive.")

        with torch.no_grad():

            for name, param in self.named_parameters():

                key = self._si_names[name]

                omega = getattr(self, f"_si_omega_{key}")

                importance = getattr(
                    self, f"_si_importance_{key}"
                )

                task_start = getattr(
                    self, f"_si_task_start_{key}"
                )

                reference = getattr(
                    self, f"_si_reference_{key}"
                )

                current = param.detach()

                total_change = current - task_start

                new_importance = omega / (
                    total_change.pow(2) + xi
                )

                importance.add_(
                    new_importance.clamp(min=0.0)
                )

                reference.copy_(current)


# class BertLayerWithAdapter(nn.Module):
#     """
#     Wraps an existing BERT Transformer layer and applies
#     an adapter to its output.
#     """

#     def __init__(self, bert_layer, adapter):

#         super().__init__()

#         self.layer = bert_layer
#         self.adapter = adapter

#     def forward(self, *args, **kwargs):

#         outputs = self.layer(*args, **kwargs)

#         if isinstance(outputs, tuple):

#             hidden_states = self.adapter(outputs[0])

#             return (hidden_states,) + outputs[1:]

#         return self.adapter(outputs)


# class BertWithAdapters(nn.Module):

#     def __init__(
#         self,
#         model_name="bert-base-uncased",
#         bottleneck_dim=64,
#         num_labels=2,
#         bert_model=None
#     ):

#         super().__init__()

#         # Load BERT, or accept an existing BERT model.
#         if bert_model is None:
#             self.bert = BertModel.from_pretrained(model_name)
#         else:
#             self.bert = bert_model

#         self.hidden_dim = self.bert.config.hidden_size
#         self.num_layers = self.bert.config.num_hidden_layers

#         # Insert one adapter after each Transformer layer.
#         for i in range(self.num_layers):

#             original_layer = self.bert.encoder.layer[i]

#             adapter = Adapter(
#                 hidden_dim=self.hidden_dim,
#                 bottleneck_dim=bottleneck_dim
#             )

#             self.bert.encoder.layer[i] = BertLayerWithAdapter(
#                 original_layer,
#                 adapter
#             )

#         # Classification head.
#         classifier_dropout = (
#             self.bert.config.classifier_dropout
#             if self.bert.config.classifier_dropout is not None
#             else self.bert.config.hidden_dropout_prob
#         )

#         self.dropout = nn.Dropout(classifier_dropout)

#         self.classifier = nn.Linear(
#             self.hidden_dim,
#             num_labels
#         )

#     # --------------------------------------------------
#     # Forward pass
#     # --------------------------------------------------

#     def forward(
#         self,
#         input_ids,
#         attention_mask=None,
#         token_type_ids=None
#     ):

#         outputs = self.bert(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             token_type_ids=token_type_ids
#         )

#         pooled_output = outputs.pooler_output

#         pooled_output = self.dropout(pooled_output)

#         logits = self.classifier(pooled_output)

#         return logits

#     # --------------------------------------------------
#     # Adapter access
#     # --------------------------------------------------

#     def iter_adapters(self):

#         """
#         Iterate over adapters in transformer-layer order.

#         Does not register the adapters a second time.
#         """

#         for layer in self.bert.encoder.layer:

#             yield layer.adapter

#     # --------------------------------------------------
#     # Model-level SI interface
#     # --------------------------------------------------

#     def si_begin_task(self):

#         """
#         Initialize SI tracking for all adapters at task start.
#         """

#         for adapter in self.iter_adapters():

#             adapter.si_begin_task()

#     def si_accumulate_step(self):

#         """
#         Accumulate SI statistics for all adapters.

#         Call after optimizer.step().
#         """

#         for adapter in self.iter_adapters():

#             adapter.si_accumulate_step()

#     def si_penalty(self):

#         """
#         Sum SI penalties across all adapters.
#         """

#         first_parameter = next(self.parameters())

#         total_penalty = torch.zeros(
#             (),
#             device=first_parameter.device
#         )

#         for adapter in self.iter_adapters():

#             total_penalty = total_penalty + adapter.si_penalty()

#         return total_penalty

#     def si_consolidate(self, xi=0.1):

#         """
#         Consolidate SI importance for all adapters
#         at the end of a task.
#         """

#         for adapter in self.iter_adapters():

#             adapter.si_consolidate(xi=xi)


# ============================================================
# BERT Transformer Layer + Adapter Bank
# ============================================================

class BertLayerWithAdapterBank(nn.Module):

    """
    Wraps one original BERT Transformer layer.

    Each layer owns its own independently parameterized
    adapter bank.

    Adapter ID "0" is reserved for the empty adapter.
    It is represented by the identity transformation and
    therefore has no actual Adapter module.
    """

    EMPTY_ADAPTER_ID = "0"

    def __init__(self, bert_layer, hidden_dim, bottleneck_dim):

        super().__init__()

        self.layer = bert_layer

        # Each adapter is registered exactly once.
        self.adapters = nn.ModuleDict()

        # Search state.
        self.candidate_ids = []
        self.register_parameter("ita", None)

        # Execution mode: "route" or "search".
        self.mode = "route"

        # Selected adapter ID for this layer.
        self.selected_adapter_id = self.EMPTY_ADAPTER_ID

        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim

    # --------------------------------------------------------
    # Adapter bank management
    # --------------------------------------------------------

    def add_adapter(self, adapter_id):

        adapter_id = str(adapter_id)

        if adapter_id == self.EMPTY_ADAPTER_ID:
            raise ValueError("'0' is reserved for the empty adapter.")

        if adapter_id in self.adapters:
            raise ValueError(
                f"Adapter {adapter_id} already exists in this layer."
            )

        reference = next(self.layer.parameters())
        self.adapters[adapter_id] = Adapter(
            hidden_dim=self.hidden_dim,
            bottleneck_dim=self.bottleneck_dim
        ).to(device=reference.device, dtype=reference.dtype)

    def get_adapter(self, adapter_id):

        adapter_id = str(adapter_id)

        if adapter_id == self.EMPTY_ADAPTER_ID:
            return None

        return self.adapters[adapter_id]

    # --------------------------------------------------------
    # Search configuration
    # --------------------------------------------------------

    def set_search_candidates(
        self,
        candidate_ids,
        new_adapter_id,
        logits_trainable=False,
        empty_logit=0.11,
        old_logit=0.14,
        new_logit=-0.08
    ):

        """
        Configure this layer for weighted architecture search.

        Provisional initialization:
            Empty adapter:  0.11
            Old adapters:   0.14
            New adapter:   -0.08

        The slightly higher old-adapter logit is our
        provisional reuse preference. These are raw logits,
        not probabilities.
        """

        candidate_ids = [str(x) for x in candidate_ids]
        new_adapter_id = str(new_adapter_id)

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Candidate IDs must be unique.")

        if self.EMPTY_ADAPTER_ID not in candidate_ids:
            raise ValueError("Empty adapter must be a candidate.")

        if new_adapter_id not in candidate_ids:
            raise ValueError("New adapter must be a candidate.")

        for adapter_id in candidate_ids:

            if adapter_id != self.EMPTY_ADAPTER_ID:
                if adapter_id not in self.adapters:
                    raise ValueError(
                        f"Adapter {adapter_id} does not exist."
                    )

        initial_logits = []

        for adapter_id in candidate_ids:

            if adapter_id == self.EMPTY_ADAPTER_ID:
                initial_logits.append(empty_logit)

            elif adapter_id == new_adapter_id:
                initial_logits.append(new_logit)

            else:
                initial_logits.append(old_logit)

        self.candidate_ids = candidate_ids

        self.ita = nn.Parameter(
            torch.tensor(
                initial_logits,
                dtype=next(self.layer.parameters()).dtype,
                device=next(self.layer.parameters()).device
            ),
            requires_grad=logits_trainable
        )

        # Only the new adapter is trainable during search.
        for adapter_id, adapter in self.adapters.items():

            is_new = adapter_id == new_adapter_id

            for param in adapter.parameters():
                param.requires_grad = is_new

        self.mode = "search"

    def set_search_logits_trainable(self, enabled=True):

        if self.ita is None:
            raise RuntimeError("Search candidates have not been set.")

        self.ita.requires_grad_(enabled)

    def get_mixing_weights(self):

        if self.ita is None:
            raise RuntimeError("Search candidates have not been set.")

        return torch.softmax(self.ita, dim=0)

    # --------------------------------------------------------
    # Discrete route configuration
    # --------------------------------------------------------

    def set_route(self, adapter_id):

        adapter_id = str(adapter_id)

        if adapter_id != self.EMPTY_ADAPTER_ID:
            if adapter_id not in self.adapters:
                raise ValueError(
                    f"Adapter {adapter_id} does not exist."
                )

        self.selected_adapter_id = adapter_id
        self.mode = "route"

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(self, *args, **kwargs):

        outputs = self.layer(*args, **kwargs)

        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs

        if self.mode == "route":

            adapter = self.get_adapter(
                self.selected_adapter_id
            )

            if adapter is None:
                adapted_states = hidden_states
            else:
                adapted_states = adapter(hidden_states)

        elif self.mode == "search":

            weights = self.get_mixing_weights()

            adapted_states = torch.zeros_like(hidden_states)

            for i, adapter_id in enumerate(self.candidate_ids):

                adapter = self.get_adapter(adapter_id)

                if adapter is None:
                    candidate_output = hidden_states
                else:
                    candidate_output = adapter(hidden_states)

                adapted_states = (
                    adapted_states
                    + weights[i] * candidate_output
                )

        else:
            raise RuntimeError(f"Unknown mode: {self.mode}")

        if isinstance(outputs, tuple):
            return (adapted_states,) + outputs[1:]

        return adapted_states


# ============================================================
# BERT with Adapter Banks
# ============================================================

class BertWithAdapterBank(nn.Module):

    def __init__(
        self,
        model_name="bert-base-uncased",
        bottleneck_dim=64,
        num_labels=2,
        bert_model=None
    ):

        super().__init__()

        if bert_model is None:
            self.bert = BertModel.from_pretrained(model_name)
        else:
            self.bert = bert_model

        self.hidden_dim = self.bert.config.hidden_size
        self.num_layers = self.bert.config.num_hidden_layers
        self.num_labels = num_labels

        # Replace each original Transformer layer with
        # a layer that owns an adapter bank.
        for i in range(self.num_layers):

            original_layer = self.bert.encoder.layer[i]

            self.bert.encoder.layer[i] = BertLayerWithAdapterBank(
                bert_layer=original_layer,
                hidden_dim=self.hidden_dim,
                bottleneck_dim=bottleneck_dim
            )

        classifier_dropout = (
            self.bert.config.classifier_dropout
            if self.bert.config.classifier_dropout is not None
            else self.bert.config.hidden_dropout_prob
        )

        self.dropout = nn.Dropout(classifier_dropout)

        # One retained classification head per task.
        self.classifier_heads = nn.ModuleDict()

        self.active_task_id = None

        # Initially, all layers use the empty adapter.
        self.current_route = [
            "0" for _ in range(self.num_layers)
        ]

    # --------------------------------------------------------
    # Layer access
    # --------------------------------------------------------

    def iter_layers(self):

        for layer in self.bert.encoder.layer:
            yield layer

    def iter_adapters(self):

        """
        Iterate over every actual adapter, layer by layer.
        Does not include the empty adapter.
        """

        for layer in self.iter_layers():

            for adapter in layer.adapters.values():
                yield adapter

    def get_adapter(self, layer_index, adapter_id):

        return self.bert.encoder.layer[
            layer_index
        ].get_adapter(adapter_id)

    # --------------------------------------------------------
    # Backbone freezing
    # --------------------------------------------------------

    def freeze_backbone(self):

        """
        Freeze original BERT parameters while leaving adapter
        parameters and classification heads independently
        controllable.
        """

        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        if self.bert.pooler is not None:

            for param in self.bert.pooler.parameters():
                param.requires_grad = False

        for layer in self.iter_layers():

            for param in layer.layer.parameters():
                param.requires_grad = False

    # --------------------------------------------------------
    # Adapter creation
    # --------------------------------------------------------

    def add_adapter(self, adapter_id):

        """
        Create one independently parameterized adapter
        in every transformer layer.

        The same ID is used across layers, but the parameters
        are NOT shared across layers.
        """

        adapter_id = str(adapter_id)

        for layer in self.iter_layers():
            layer.add_adapter(adapter_id)

    # --------------------------------------------------------
    # Candidate configuration
    # --------------------------------------------------------

    def set_search_candidates(
        self,
        candidates_by_layer,
        new_adapter_id,
        logits_trainable=False,
        empty_logit=0.11,
        old_logit=0.14,
        new_logit=-0.08
    ):

        """
        candidates_by_layer is a list containing one candidate
        ID list per transformer layer.

        Example:
            [
                ["0", "1", "2"],
                ["0", "1", "2"],
                ...
            ]
        """

        if len(candidates_by_layer) != self.num_layers:
            raise ValueError(
                "Must provide candidates for every BERT layer."
            )

        for layer, candidates in zip(
            self.iter_layers(),
            candidates_by_layer
        ):

            layer.set_search_candidates(
                candidate_ids=candidates,
                new_adapter_id=new_adapter_id,
                logits_trainable=logits_trainable,
                empty_logit=empty_logit,
                old_logit=old_logit,
                new_logit=new_logit
            )

    def set_search_logits_trainable(self, enabled=True):

        for layer in self.iter_layers():
            layer.set_search_logits_trainable(enabled)

    def get_mixing_weights(self):

        return [
            layer.get_mixing_weights()
            for layer in self.iter_layers()
        ]

    # --------------------------------------------------------
    # Route selection
    # --------------------------------------------------------

    def select_route(self):

        """
        Select the highest-weight candidate independently
        at every transformer layer.
        """

        route = []

        for layer in self.iter_layers():

            weights = layer.get_mixing_weights()

            best_index = torch.argmax(weights).item()

            selected_id = layer.candidate_ids[best_index]

            route.append(selected_id)

        return route

    def set_route(self, route):

        if len(route) != self.num_layers:
            raise ValueError(
                "Route must contain one adapter ID per layer."
            )

        route = [str(x) for x in route]

        for layer, adapter_id in zip(
            self.iter_layers(),
            route
        ):

            layer.set_route(adapter_id)

        self.current_route = route

    # --------------------------------------------------------
    # Fine-tuning configuration
    # --------------------------------------------------------

    def configure_finetuning(
        self,
        route,
        active_task_id
    ):

        """
        Enable gradients for selected adapters only.

        Both old and new selected adapters are trainable.
        Learning-rate differences will be configured in the
        training script.
        """

        self.set_search_logits_trainable(False)
        self.set_route(route)

        for layer_index, layer in enumerate(self.iter_layers()):

            selected_id = str(route[layer_index])

            for adapter_id, adapter in layer.adapters.items():

                is_selected = adapter_id == selected_id

                for param in adapter.parameters():
                    param.requires_grad = is_selected

        # Freeze every classifier head first.
        for head in self.classifier_heads.values():

            for param in head.parameters():
                param.requires_grad = False

        # Enable the current task's head.
        active_task_id = str(active_task_id)

        if active_task_id not in self.classifier_heads:
            raise ValueError(
                f"No classifier head for task {active_task_id}."
            )

        self.active_task_id = active_task_id

        for param in self.classifier_heads[active_task_id].parameters():
            param.requires_grad = True

    # --------------------------------------------------------
    # Classification heads
    # --------------------------------------------------------

    def add_task_head(self, task_id):

        task_id = str(task_id)

        if task_id in self.classifier_heads:
            raise ValueError(
                f"Classifier head for task {task_id} already exists."
            )

        head = nn.Linear(self.hidden_dim, self.num_labels)

        # Put newly created head on the same device and dtype
        # as the existing model parameters.
        reference_param = next(self.bert.parameters())

        head = head.to(
            device=reference_param.device,
            dtype=reference_param.dtype
        )

        self.classifier_heads[task_id] = head

        return head

    def set_active_task(self, task_id):

        task_id = str(task_id)

        if task_id not in self.classifier_heads:
            raise ValueError(
                f"No classifier head for task {task_id}."
            )

        self.active_task_id = task_id

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(
        self,
        input_ids,
        attention_mask=None,
        token_type_ids=None,
        task_id=None
    ):

        if task_id is None:
            task_id = self.active_task_id

        if task_id is None:
            raise RuntimeError(
                "Specify task_id or set an active task."
            )

        task_id = str(task_id)

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        pooled_output = outputs.pooler_output

        pooled_output = self.dropout(pooled_output)

        logits = self.classifier_heads[task_id](pooled_output)

        return logits

    # --------------------------------------------------------
    # SI interface
    # --------------------------------------------------------

    def si_begin_task(self, route):

        """
        Start SI tracking for adapters selected by the route.

        This includes newly created adapters: they receive
        their first importance estimate at task completion.
        """

        for layer_index, adapter_id in enumerate(route):

            adapter = self.get_adapter(
                layer_index,
                adapter_id
            )

            if adapter is not None:
                adapter.si_begin_task()

    
    def si_accumulate_step(self, route, ce_gradients_by_adapter):

        """
        Accumulate SI only for adapters selected by the route.

        Uses saved, unclipped CE-only gradients.

        Args:
            route: Selected adapter ID for each layer.
            ce_gradients_by_adapter: Dictionary mapping
                (layer_index, adapter_id) to parameter-gradient
                dictionaries.
        """

        for layer_index, adapter_id in enumerate(route):

            adapter = self.get_adapter(
                layer_index,
                adapter_id
            )

            if adapter is not None:

                gradients = ce_gradients_by_adapter.get(
                    (layer_index, adapter_id),
                    {}
                )

                adapter.si_accumulate_step(gradients)


    def si_penalty(self, old_adapter_ids_by_layer):

        """
        Calculate SI penalty only for previously learned
        adapters selected by the current task.

        old_adapter_ids_by_layer contains the old adapter IDs
        at each layer. New adapters must be excluded.
        """

        first_param = next(self.parameters())

        total_penalty = torch.zeros(
            (),
            device=first_param.device
        )

        for layer_index, adapter_ids in enumerate(
            old_adapter_ids_by_layer
        ):

            for adapter_id in adapter_ids:

                adapter = self.get_adapter(
                    layer_index,
                    adapter_id
                )

                if adapter is not None:
                    total_penalty = (
                        total_penalty + adapter.si_penalty()
                    )

        return total_penalty

    def si_consolidate(self, route, xi):

        """
        Consolidate selected adapters at the end of a task.

        Old selected adapters accumulate additional importance.
        New selected adapters receive their first importance.
        """

        for layer_index, adapter_id in enumerate(route):

            adapter = self.get_adapter(
                layer_index,
                adapter_id
            )

            if adapter is not None:
                adapter.si_consolidate(xi=xi)
