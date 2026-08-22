# ruff: noqa: E402
from unittest.mock import patch

import torch


# Setup CPU mock for liger_kernel if not installed
import sys
import types

try:
    import liger_kernel.transformers.fused_linear_cross_entropy
except Exception:
    class MockLigerFusedLinearCrossEntropyLoss(torch.nn.Module):
        def __init__(self, ignore_index=-100, reduction="mean", **kwargs):
            super().__init__()
            self.ignore_index = ignore_index
            self.reduction = reduction

        def forward(self, lin_weight, _input, target, bias=None):
            logits = torch.matmul(_input, lin_weight.t())
            if bias is not None:
                logits = logits + bias
            return torch.nn.functional.cross_entropy(
                logits.float(), target, ignore_index=self.ignore_index, reduction=self.reduction
            )

    m_flce = types.ModuleType("liger_kernel.transformers.fused_linear_cross_entropy")
    m_flce.LigerFusedLinearCrossEntropyLoss = MockLigerFusedLinearCrossEntropyLoss
    m_tr = types.ModuleType("liger_kernel.transformers")
    m_tr.fused_linear_cross_entropy = m_flce
    m_liger = types.ModuleType("liger_kernel")
    m_liger.transformers = m_tr

    sys.modules["liger_kernel"] = m_liger
    sys.modules["liger_kernel.transformers"] = m_tr
    sys.modules["liger_kernel.transformers.fused_linear_cross_entropy"] = m_flce

# Mock LigerFusedLinearCrossEntropyLoss.forward on CPU environments
def mock_lce_forward(self, lin_weight, _input, target, bias=None):
    # lin_weight shape: [vocab_size, hidden_size]
    # _input shape: [num_tokens, hidden_size]
    # target shape: [num_tokens]
    logits = torch.matmul(_input, lin_weight.t())
    if bias is not None:
        logits = logits + bias
    return torch.nn.functional.cross_entropy(
        logits.float(), target, ignore_index=self.ignore_index, reduction=self.reduction
    )


# Apply the patch before importing anything else that might import liger_kernel
patcher = patch(
    "liger_kernel.transformers.fused_linear_cross_entropy.LigerFusedLinearCrossEntropyLoss.forward", mock_lce_forward
)
patcher.start()

from transformers import (
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)


def test_qwen3_5_mtp_training():
    # 1. Define tiny config to allow CPU execution
    text_config = Qwen3_5TextConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        max_position_embeddings=512,
        layer_types=["linear_attention", "full_attention"],
        vocab_size=1000,
    )

    vision_config = Qwen3_5VisionConfig(
        hidden_size=64,
        depth=2,
        num_heads=2,
        out_hidden_size=128,
    )

    config = Qwen3_5Config(
        text_config=text_config,
        vision_config=vision_config,
    )

    # 2. Instantiate Qwen 3.5 model
    model = Qwen3_5ForConditionalGeneration(config)
    model.train()

    # 3. Create dummy inputs
    batch_size = 2
    seq_len = 16

    input_ids = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)

    # 4. Call forward_mtp
    num_mtp_steps = 3
    outputs = model.forward_mtp(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        num_mtp_steps=num_mtp_steps,
    )

    # 5. Assertions on output structure
    assert outputs.loss is not None, "Total loss is None"
    assert outputs.loss_0 is not None, "Base loss loss_0 is None"
    assert outputs.mtp_losses is not None, "MTP losses list is None"
    assert len(outputs.mtp_losses) == num_mtp_steps, (
        f"Expected {num_mtp_steps} MTP losses, got {len(outputs.mtp_losses)}"
    )

    # 6. Verify backpropagation
    # Backpropagate total loss
    outputs.loss.backward()

    # Verify gradients computed for base model parameters
    base_grad = model.model.language_model.layers[0].mlp.gate_proj.weight.grad
    assert base_grad is not None, "Base model parameter did not receive gradients"
    assert torch.sum(torch.abs(base_grad)) > 0, "Base model parameter gradient is zero"

    # Verify gradients computed for MTP module parameters
    mtp_fc_grad = model.mtp.fc.weight.grad
    assert mtp_fc_grad is not None, "MTP FC layer did not receive gradients"
    assert torch.sum(torch.abs(mtp_fc_grad)) > 0, "MTP FC layer gradient is zero"

    mtp_layer_grad = model.mtp.layers[0].mlp.gate_proj.weight.grad
    assert mtp_layer_grad is not None, "MTP Transformer layer did not receive gradients"
    assert torch.sum(torch.abs(mtp_layer_grad)) > 0, "MTP Transformer layer gradient is zero"

    print("Success! Test passed successfully.")


if __name__ == "__main__":
    test_qwen3_5_mtp_training()
