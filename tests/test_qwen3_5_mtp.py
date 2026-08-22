# ruff: noqa: E402
import torch
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)


def create_tiny_model():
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

    return Qwen3_5ForConditionalGeneration(config)


def test_qwen3_5_mtp_training_standard():
    print("--- Testing forward_mtp (per_example_loss=False) ---")
    torch.manual_seed(42)
    model = create_tiny_model()
    model.train()

    batch_size = 2
    seq_len = 16

    input_ids = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)

    num_mtp_steps = 3
    outputs = model.forward_mtp(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        num_mtp_steps=num_mtp_steps,
        per_example_loss=False,
    )

    assert outputs.loss is not None and outputs.loss.ndim == 0, "Total loss is not a scalar"
    assert outputs.loss_0 is not None and outputs.loss_0.ndim == 0, "Base loss loss_0 is not a scalar"
    assert outputs.mtp_losses is not None, "MTP losses list is None"
    assert len(outputs.mtp_losses) == num_mtp_steps, (
        f"Expected {num_mtp_steps} MTP losses, got {len(outputs.mtp_losses)}"
    )

    # Backpropagate total loss
    outputs.loss.backward()

    base_grad = model.model.language_model.layers[0].mlp.gate_proj.weight.grad
    assert base_grad is not None and torch.sum(torch.abs(base_grad)) > 0, "Base model parameter gradient is zero"

    mtp_fc_grad = model.mtp.fc.weight.grad
    assert mtp_fc_grad is not None and torch.sum(torch.abs(mtp_fc_grad)) > 0, "MTP FC layer gradient is zero"

    mtp_layer_grad = model.mtp.layers[0].mlp.gate_proj.weight.grad
    assert mtp_layer_grad is not None and torch.sum(torch.abs(mtp_layer_grad)) > 0, "MTP Transformer layer gradient is zero"

    print("Standard MTP training test passed successfully.")


def test_qwen3_5_mtp_training_per_example():
    print("--- Testing forward_mtp (per_example_loss=True) ---")
    torch.manual_seed(42)
    model = create_tiny_model()
    model.train()

    batch_size = 2
    seq_len = 16

    input_ids = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = torch.randint(10, 900, (batch_size, seq_len), dtype=torch.long)
    # Mask out prompt for sample 0 and sample 1 differently
    labels[0, :4] = -100
    labels[1, :8] = -100

    num_mtp_steps = 2
    outputs = model.forward_mtp(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        num_mtp_steps=num_mtp_steps,
        per_example_loss=True,
    )

    assert outputs.loss is not None and outputs.loss.shape == (batch_size,), f"Expected shape ({batch_size},), got {outputs.loss.shape}"
    assert outputs.loss_0 is not None and outputs.loss_0.shape == (batch_size,)
    assert outputs.mtp_losses is not None and len(outputs.mtp_losses) == num_mtp_steps
    for k, mtp_l in enumerate(outputs.mtp_losses):
        assert mtp_l.shape == (batch_size,), f"MTP step {k} shape mismatch: {mtp_l.shape}"

    # Backpropagate mean loss
    total_loss = outputs.loss.mean()
    total_loss.backward()

    base_grad = model.model.language_model.layers[0].mlp.gate_proj.weight.grad
    assert base_grad is not None and torch.sum(torch.abs(base_grad)) > 0, "Base model parameter gradient is zero"

    mtp_fc_grad = model.mtp.fc.weight.grad
    assert mtp_fc_grad is not None and torch.sum(torch.abs(mtp_fc_grad)) > 0, "MTP FC layer gradient is zero"

    print("Per-example MTP training test passed successfully.")


if __name__ == "__main__":
    test_qwen3_5_mtp_training_standard()
    test_qwen3_5_mtp_training_per_example()
    print("\nALL QWEN 3.5 MTP TESTS PASSED!")
