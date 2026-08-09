# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for a frozen guide LoRA shared by actor training and rollout."""

import copy
import math
import os
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Mapping

import torch


def guide_lora_enabled(model_config: Any) -> bool:
    guide_config = model_config.get("guide_lora", {})
    return bool(guide_config and guide_config.get("adapter_path"))


def get_rollout_lora_rank(model_config: Any) -> int:
    """Return the maximum adapter rank needed by the rollout engine."""
    lora_config = model_config.get("lora", {})
    target_rank = int(lora_config.get("rank", 0) or model_config.get("lora_rank", 0))
    if lora_config.get("merge", False):
        return 0
    if not guide_lora_enabled(model_config):
        return target_rank
    # Full-parameter RL sends guide-composed full weights, not a rollout LoRA.
    if target_rank <= 0:
        return 0
    guide_rank = int(model_config.get("guide_lora", {}).get("rank", 0))
    if guide_rank <= 0:
        raise ValueError("guide_lora.rank must be positive.")
    return target_rank + guide_rank


def compute_guide_alpha(
    global_step: int,
    initial_alpha: float,
    anneal_steps: int,
    final_alpha: float = 0.0,
) -> float:
    """Linearly decay to ``final_alpha``, then keep it constant."""
    if initial_alpha < 0:
        raise ValueError(f"guide initial_alpha must be non-negative, got {initial_alpha}.")
    if final_alpha < 0 or final_alpha > initial_alpha:
        raise ValueError(
            f"guide final_alpha must be in [0, initial_alpha], got {final_alpha}."
        )
    if anneal_steps <= 0:
        raise ValueError(f"guide anneal_steps must be positive, got {anneal_steps}.")
    step = max(int(global_step), 0)
    if step >= anneal_steps:
        return float(final_alpha)
    progress = step / anneal_steps
    return float(initial_alpha) + (float(final_alpha) - float(initial_alpha)) * progress


def _load_adapter_weights(adapter_path: str) -> OrderedDict[str, torch.Tensor]:
    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_path, "adapter_model.bin")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        return OrderedDict(load_file(safetensors_path, device="cpu"))
    if os.path.isfile(bin_path):
        return OrderedDict(torch.load(bin_path, map_location="cpu", weights_only=True))
    raise FileNotFoundError(
        f"No adapter_model.safetensors or adapter_model.bin found under guide adapter path: {adapter_path}"
    )


def load_guide_lora(adapter_path: str):
    """Load a local PEFT LoRA config and its tensors on CPU."""
    from peft import LoraConfig

    config = LoraConfig.from_pretrained(adapter_path)
    if getattr(config, "use_dora", False):
        raise ValueError("guide_lora does not support DoRA adapters.")
    if getattr(config, "rank_pattern", None) or getattr(config, "alpha_pattern", None):
        raise ValueError("guide_lora currently requires uniform rank and alpha (no rank/alpha patterns).")
    return config, _load_adapter_weights(adapter_path)


def _find_guide_tensor(
    guide_by_key: Mapping[str, torch.Tensor], module_name: str, tensor_name: str
) -> torch.Tensor:
    wanted = _normalized_key(f"{module_name}.{tensor_name}")
    if wanted in guide_by_key:
        return guide_by_key[wanted]
    matches = [
        tensor
        for name, tensor in guide_by_key.items()
        if name.endswith(wanted) or wanted.endswith(name)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one guide tensor matching {wanted}, found {len(matches)}.")
    return matches[0]


def attach_frozen_guide_lora(
    module: torch.nn.Module, guide_config: Any, guide_params: Mapping[str, torch.Tensor]
) -> None:
    """Attach a differentiable frozen guide branch to LoRA or full-model layers.

    Guide tensors are non-persistent buffers, so they follow FSDP device/dtype
    moves but are excluded from the optimizer and target-policy checkpoints.
    """
    if getattr(guide_config, "use_dora", False):
        raise ValueError("guide_lora does not support DoRA adapters.")
    if float(getattr(guide_config, "lora_dropout", 0.0)) != 0.0:
        raise ValueError("guide_lora requires lora_dropout=0 to match rollout inference.")

    target_config = getattr(module, "peft_config", {}).get("default")
    if target_config is not None and _target_modules(target_config) != _target_modules(guide_config):
        raise ValueError("Target and guide LoRA adapters must use the same target_modules.")

    guide_by_key = {_normalized_key(name): tensor for name, tensor in guide_params.items()}
    scaling = _lora_scaling(guide_config)
    expected = sum(name.endswith(".lora_A.weight") for name in guide_by_key)
    attached = 0

    def add_guide_branch(layer, inputs, output):
        if not layer._verl_guide_active:
            return output
        hidden_states = inputs[0].to(layer._verl_guide_lora_A.dtype)
        guide_output = torch.nn.functional.linear(hidden_states, layer._verl_guide_lora_A)
        guide_output = torch.nn.functional.linear(guide_output, layer._verl_guide_lora_B)
        guide_output = guide_output * layer._verl_guide_scaling * layer._verl_guide_alpha
        return output + guide_output.to(output.dtype)

    for name, layer in module.named_modules():
        target_lora = hasattr(layer, "lora_A") and "default" in layer.lora_A
        if not target_lora and not isinstance(layer, torch.nn.Linear):
            continue
        try:
            guide_a = _find_guide_tensor(guide_by_key, name, "lora_A.weight")
            guide_b = _find_guide_tensor(guide_by_key, name, "lora_B.weight")
        except ValueError:
            if target_lora:
                raise
            continue

        in_features = layer.lora_A["default"].weight.shape[1] if target_lora else layer.in_features
        out_features = layer.lora_B["default"].weight.shape[0] if target_lora else layer.out_features
        if guide_a.shape[1] != in_features or guide_b.shape[0] != out_features:
            raise ValueError(f"Incompatible guide LoRA shapes for module {name}.")

        layer.register_buffer("_verl_guide_lora_A", guide_a.contiguous(), persistent=False)
        layer.register_buffer("_verl_guide_lora_B", guide_b.contiguous(), persistent=False)
        layer.register_buffer("_verl_guide_alpha", torch.tensor(0.0), persistent=False)
        layer._verl_guide_scaling = scaling
        layer._verl_guide_active = False
        layer.register_forward_hook(add_guide_branch)
        attached += 1

    if attached != expected:
        raise ValueError(f"Attached {attached} of {expected} frozen guide LoRA branches.")


def map_guide_lora_to_weights(
    param_names: Any, guide_config: Any, guide_params: Mapping[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Map full-model weight names to lazy guide LoRA factors."""
    normalized_params = {name: _normalized_key(name) for name in param_names}
    guide_by_key = {_normalized_key(name): tensor for name, tensor in guide_params.items()}
    scaling = _lora_scaling(guide_config)
    mapped = {}
    for a_name, guide_a in guide_by_key.items():
        if not a_name.endswith(".lora_A.weight"):
            continue
        b_name = a_name.removesuffix(".lora_A.weight") + ".lora_B.weight"
        if b_name not in guide_by_key:
            raise ValueError(f"Guide adapter is missing tensor: {b_name}")
        module_name = a_name.removesuffix(".lora_A.weight")
        matches = [
            name
            for name, normalized_name in normalized_params.items()
            if normalized_name.endswith(".weight")
            and (
                normalized_name.removesuffix(".weight").endswith(module_name)
                or module_name.endswith(normalized_name.removesuffix(".weight"))
            )
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one full weight matching {module_name}, found {len(matches)}.")
        mapped[matches[0]] = (guide_a, guide_by_key[b_name], scaling)
    if not mapped:
        raise ValueError("Guide adapter contains no LoRA weight pairs.")
    return mapped


def set_frozen_guide_alpha(module: torch.nn.Module, alpha: float) -> None:
    """Set the actor-side guide coefficient without changing trainable parameters."""
    if alpha < 0:
        raise ValueError(f"guide alpha must be non-negative, got {alpha}.")
    found = False
    for layer in module.modules():
        guide_alpha = getattr(layer, "_verl_guide_alpha", None)
        if guide_alpha is not None:
            guide_alpha.fill_(float(alpha))
            layer._verl_guide_active = alpha > 0.0
            found = True
    if not found:
        raise RuntimeError("The actor has no frozen guide LoRA branch.")


@contextmanager
def disable_frozen_guide_lora(module: torch.nn.Module):
    """Temporarily disable guide hooks, restoring their exact prior state."""
    states = []
    for layer in module.modules():
        if hasattr(layer, "_verl_guide_active"):
            states.append((layer, layer._verl_guide_active))
            layer._verl_guide_active = False
    try:
        yield
    finally:
        for layer, active in states:
            layer._verl_guide_active = active


def _lora_scaling(config: Any) -> float:
    rank = int(config.r)
    denominator = math.sqrt(rank) if getattr(config, "use_rslora", False) else rank
    return float(config.lora_alpha) / denominator


def _normalized_key(name: str) -> str:
    return name.replace(".default.", ".")


def _target_modules(config: Any) -> set[str]:
    modules = config.target_modules
    return {modules} if isinstance(modules, str) else set(modules)


def compose_guide_lora(
    target_params: Mapping[str, torch.Tensor],
    target_config: Any,
    guide_params: Mapping[str, torch.Tensor],
    guide_config: Any,
    alpha: float,
) -> tuple[OrderedDict[str, torch.Tensor], Any]:
    """Compose target plus alpha times guide as one concatenated LoRA.

    The returned adapter uses unit scaling. Each B matrix is pre-scaled by its
    source adapter's PEFT scaling, while A matrices are concatenated unchanged.
    """
    if alpha < 0:
        raise ValueError(f"guide alpha must be non-negative, got {alpha}.")
    if alpha == 0:
        return OrderedDict(target_params), target_config
    if getattr(target_config, "use_dora", False) or getattr(guide_config, "use_dora", False):
        raise ValueError("guide_lora does not support DoRA adapters.")
    if getattr(target_config, "rank_pattern", None) or getattr(target_config, "alpha_pattern", None):
        raise ValueError("guide_lora currently requires a uniform target LoRA rank and alpha.")
    if _target_modules(target_config) != _target_modules(guide_config):
        raise ValueError("Target and guide LoRA adapters must use the same target_modules.")

    guide_by_key = {_normalized_key(name): tensor for name, tensor in guide_params.items()}
    target_scaling = _lora_scaling(target_config)
    guide_scaling = _lora_scaling(guide_config) * float(alpha)
    composed: OrderedDict[str, torch.Tensor] = OrderedDict()

    for name, target_tensor in target_params.items():
        normalized_name = _normalized_key(name)
        guide_tensor = guide_by_key.get(normalized_name)
        if guide_tensor is None:
            raise ValueError(f"Guide adapter is missing tensor matching target tensor: {name}")
        guide_tensor = guide_tensor.to(device=target_tensor.device, dtype=target_tensor.dtype)
        if normalized_name.endswith(".lora_A.weight"):
            if target_tensor.shape[1:] != guide_tensor.shape[1:]:
                raise ValueError(f"Incompatible LoRA A shapes for {name}: {target_tensor.shape}, {guide_tensor.shape}")
            composed[name] = torch.cat((target_tensor, guide_tensor), dim=0)
        elif normalized_name.endswith(".lora_B.weight"):
            if target_tensor.shape[:1] != guide_tensor.shape[:1]:
                raise ValueError(f"Incompatible LoRA B shapes for {name}: {target_tensor.shape}, {guide_tensor.shape}")
            composed[name] = torch.cat(
                (target_tensor * target_scaling, guide_tensor * guide_scaling), dim=1
            )
        else:
            raise ValueError(f"Unsupported non-LoRA tensor in guide composition: {name}")

    extra_guide_keys = set(guide_by_key) - {_normalized_key(name) for name in target_params}
    if extra_guide_keys:
        raise ValueError(f"Guide adapter contains unmatched tensors, for example: {next(iter(extra_guide_keys))}")

    combined_config = copy.deepcopy(target_config)
    combined_rank = int(target_config.r) + int(guide_config.r)
    combined_config.r = combined_rank
    combined_config.lora_alpha = combined_rank
    combined_config.use_rslora = False
    combined_config.rank_pattern = {}
    combined_config.alpha_pattern = {}
    return composed, combined_config
