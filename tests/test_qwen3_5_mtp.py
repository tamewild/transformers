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


def test_qwen3_5_mtp_single_sequence():
    print("--- Testing forward_mtp (single sequence, N=1) ---")
    torch.manual_seed(42)
    model = create_tiny_model()
    model.train()

    seq_len = 16
    input_ids = torch.randint(10, 900, (1, seq_len), dtype=torch.long)
    labels = torch.randint(10, 900, (1, seq_len), dtype=torch.long)
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    labels[0, 0] = -100

    num_mtp_steps = 2
    outputs = model.forward_mtp(
        input_ids=input_ids,
        position_ids=position_ids,
        labels=labels,
        num_mtp_steps=num_mtp_steps,
        per_example_loss=False,
    )

    assert outputs.loss is not None and outputs.loss.ndim == 0, "Total loss is not a scalar"
    assert outputs.loss_0 is not None and outputs.loss_0.ndim == 0, "Base loss loss_0 is not a scalar"
    assert outputs.mtp_losses is not None and len(outputs.mtp_losses) == num_mtp_steps
    assert outputs.mtp_losses[0].ndim == 0, "MTP step loss is not a scalar"

    # Backpropagate total loss
    outputs.loss.backward()

    base_grad = model.model.language_model.layers[0].mlp.gate_proj.weight.grad
    assert base_grad is not None and torch.sum(torch.abs(base_grad)) > 0, "Base model parameter gradient is zero"

    mtp_fc_grad = model.mtp.fc.weight.grad
    assert mtp_fc_grad is not None and torch.sum(torch.abs(mtp_fc_grad)) > 0, "MTP FC layer gradient is zero"

    mtp_layer_grad = model.mtp.layers[0].mlp.gate_proj.weight.grad
    assert mtp_layer_grad is not None and torch.sum(torch.abs(mtp_layer_grad)) > 0, "MTP Transformer layer gradient is zero"

    print("Single sequence MTP training test passed successfully.")


def test_qwen3_5_mtp_packed_sequences():
    print("--- Testing forward_mtp (packed sequences, N=3) ---")
    torch.manual_seed(42)
    model = create_tiny_model()
    model.train()

    # Three sequences of different lengths
    seq1_ids = torch.tensor([12, 15, 20, 25, 30, 35, 40], dtype=torch.long)
    seq2_ids = torch.tensor([50, 55, 60, 65, 70], dtype=torch.long)
    seq3_ids = torch.tensor([80, 85, 90, 95], dtype=torch.long)

    seq1_lbl = torch.tensor([-100, -100, 20, 25, 30, 35, 40], dtype=torch.long)
    seq2_lbl = torch.tensor([-100, 55, 60, 65, 70], dtype=torch.long)
    seq3_lbl = torch.tensor([-100, -100, -100, 95], dtype=torch.long)

    seq_lengths = [len(seq1_ids), len(seq2_ids), len(seq3_ids)]  # [7, 5, 4]
    packed_ids = torch.cat([seq1_ids, seq2_ids, seq3_ids]).unsqueeze(0)  # (1, 16)
    packed_lbl = torch.cat([seq1_lbl, seq2_lbl, seq3_lbl]).unsqueeze(0)  # (1, 16)

    # Position ids with reset per sequence: [0, 1, ..., 6, 0, 1, ..., 4, 0, 1, 2, 3]
    pos1 = torch.arange(len(seq1_ids), dtype=torch.long)
    pos2 = torch.arange(len(seq2_ids), dtype=torch.long)
    pos3 = torch.arange(len(seq3_ids), dtype=torch.long)
    packed_pos = torch.cat([pos1, pos2, pos3]).unsqueeze(0)  # (1, 16)

    # In padding-free, label at position 0 is set to -100
    packed_lbl[packed_pos == 0] = -100

    num_mtp_steps = 2
    outputs = model.forward_mtp(
        input_ids=packed_ids,
        position_ids=packed_pos,
        labels=packed_lbl,
        num_mtp_steps=num_mtp_steps,
        per_example_loss=True,
        seq_lengths=seq_lengths,
    )

    num_examples = len(seq_lengths)
    assert outputs.loss is not None and outputs.loss.shape == (num_examples,), (
        f"Expected shape ({num_examples},), got {outputs.loss.shape}"
    )
    assert outputs.loss_0 is not None and outputs.loss_0.shape == (num_examples,)
    assert outputs.mtp_losses is not None and len(outputs.mtp_losses) == num_mtp_steps
    for k, mtp_l in enumerate(outputs.mtp_losses):
        assert mtp_l.shape == (num_examples,), f"MTP step {k} shape mismatch: {mtp_l.shape}"

    # Backward pass
    total_loss = outputs.loss.mean()
    total_loss.backward()

    base_grad = model.model.language_model.layers[0].mlp.gate_proj.weight.grad
    assert base_grad is not None and torch.sum(torch.abs(base_grad)) > 0, "Base model parameter gradient is zero"

    mtp_fc_grad = model.mtp.fc.weight.grad
    assert mtp_fc_grad is not None and torch.sum(torch.abs(mtp_fc_grad)) > 0, "MTP FC layer gradient is zero"

    mtp_layer_grad = model.mtp.layers[0].mlp.gate_proj.weight.grad
    assert mtp_layer_grad is not None and torch.sum(torch.abs(mtp_layer_grad)) > 0, "MTP Transformer layer gradient is zero"

    print("Packed sequences MTP training test passed successfully.")


if __name__ == "__main__":
    test_qwen3_5_mtp_single_sequence()
    test_qwen3_5_mtp_packed_sequences()
    print("\nALL QWEN 3.5 MTP TESTS PASSED!")
