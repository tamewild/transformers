# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Qwen3.5 model."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...masking_utils import create_causal_mask
from ...modeling_layers import GenericForSequenceClassification, GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..qwen3.modeling_qwen3 import Qwen3ForCausalLM
from ..qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from ..qwen3_next.modeling_qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextGatedDeltaNet,
    Qwen3NextMLP,
    Qwen3NextModel,
    Qwen3NextPreTrainedModel,
    Qwen3NextRMSNorm,
    apply_mask_to_padding_states,
)
from ..qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig
from ..qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="Qwen/Qwen3.5-27B")
@strict
class Qwen3_5TextConfig(Qwen3NextConfig):
    r"""
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the convolution used in linear attention layers.
    linear_key_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key head in linear attention.
    linear_value_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each value head in linear attention.
    linear_num_key_heads (`int`, *optional*, defaults to 16):
        Number of key heads used in linear attention layers.
    linear_num_value_heads (`int`, *optional*, defaults to 32):
        Number of value heads used in linear attention layers.
    mtp_num_hidden_layers (<fill_type>):
        <fill_docstring>
    mtp_use_dedicated_embeddings (<fill_type>):
        <fill_docstring>

    ```python
    >>> from transformers import Qwen3_5TextModel, Qwen3_5TextConfig

    >>> # Initializing a Qwen3.5 style configuration
    >>> configuration =  Qwen3_5TextConfig()

    >>> # Initializing a model from the Qwen3.5-9B style configuration
    >>> model = Qwen3_5TextModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "qwen3_5_text"
    base_config_key = "text_config"

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.k_norm": "replicated_with_grad_allreduce",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_key_value_heads: int = 4

    decoder_sparse_step = AttributeError()
    norm_topk_prob = AttributeError()
    mlp_only_layers = AttributeError()
    moe_intermediate_size = AttributeError()
    shared_expert_intermediate_size = AttributeError()
    num_experts_per_tok = AttributeError()
    num_experts = AttributeError()
    output_router_logits = AttributeError()
    router_aux_loss_coef = AttributeError()
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        del self.mlp_only_layers


@auto_docstring(checkpoint="Qwen/Qwen3.5-27B")
@strict
class Qwen3_5VisionConfig(Qwen3VLVisionConfig):
    r"""
    out_hidden_size (`int`, *optional*, defaults to 3584):
        The output hidden size of the vision model.
    num_position_embeddings (`int`, *optional*, defaults to 2304):
        The maximum sequence length that this model might ever be used with
    """

    deepstack_visual_indexes = AttributeError()


@auto_docstring(checkpoint="Qwen/Qwen3.5-27B")
@strict
class Qwen3_5Config(Qwen3VLConfig):
    r"""
    Example:

    ```python
    >>> from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config

    >>> # Initializing a Qwen3.5 style configuration
    >>> configuration = Qwen3_5Config()

    >>> # Initializing a model from the Qwen3.5-9B style configuration
    >>> model = Qwen3_5ForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054


class Qwen3_5VisionRotaryEmbedding(Qwen3VLVisionRotaryEmbedding):
    pass


class Qwen3_5TextRotaryEmbedding(Qwen3VLTextRotaryEmbedding):
    def __init__(self, config: Qwen3_5TextConfig, device=None):
        super().__init__()
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    def compute_default_rope_parameters(
        config: Qwen3_5TextConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor


class Qwen3_5GatedDeltaNet(Qwen3NextGatedDeltaNet):
    def __init__(self, config: Qwen3_5Config, layer_idx: int):
        super().__init__(config, layer_idx)

        del projection_size_qkvz  # noqa: F821
        del projection_size_ba  # noqa: F821
        del self.in_proj_qkvz
        del self.in_proj_ba

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def fix_query_key_value_ordering(self):
        raise AttributeError("Not needed for Qwen3.5 Series")

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape

        # We have cached `conv_state` / `recurrent_state` to continue from. The two cached modes
        # (single-token decode and chunk-tokens continuation) share the state read here; they only
        # diverge in how the conv input is assembled and which kernel consumes the states below,
        # which we gate locally on `seq_len`.
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)

        # getting projected states from cache if it exists
        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if use_precomputed_states and seq_len == 1:
            # Single-token cached decode: the fused per-step kernel updates the conv state in-place.
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            # Multi-token forward (prefill, or chunked-tokens decode when the cache has prior state).
            if use_precomputed_states:
                # Cached chunked-tokens decode: prepend the cached conv context so the causal conv
                # sees the correct left-context rather than zero-padding. Dropped from the output
                # at the end of this branch.
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            if cache_params is not None:
                new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.update_conv_state(new_conv_state, self.layer_idx)
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                )
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
            if use_precomputed_states:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )

        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        else:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        # Update cache
        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output


class Qwen3_5Attention(Qwen3NextAttention):
    pass


class Qwen3_5MLP(Qwen3NextMLP):
    def __init__(self, config: Qwen3_5Config, intermediate_size: int):
        super().__init__(config, intermediate_size)
        self.intermediate_size = intermediate_size


class Qwen3_5RMSNorm(Qwen3NextRMSNorm):
    pass


class Qwen3_5DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.FloatTensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Token Mixer
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
            )
        elif self.layer_type == "full_attention":
            # Self Attention
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3_5PreTrainedModel(Qwen3NextPreTrainedModel):
    config: Qwen3_5Config
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]
    _can_record_outputs = {
        "hidden_states": Qwen3_5DecoderLayer,
        "attentions": Qwen3_5Attention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Qwen3_5GatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(0, 16).log_())
        # We initialize with 0s to be 1 centered as the RMSNorm here does (1 + weight)
        elif isinstance(module, Qwen3_5RMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Qwen3_5VisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)


class Qwen3_5VisionModel(Qwen3VLVisionModel):
    config: Qwen3_5VisionConfig
    _no_split_modules = ["Qwen3_5VisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        del self.deepstack_visual_indexes
        del self.deepstack_merger_list

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            # Select dtype based on the following factors:
            #  - FA2 requires that cu_seqlens_q must have dtype int32
            #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
            # See https://github.com/huggingface/transformers/pull/34852 for more information
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )


class Qwen3_5ModelOutputWithPast(Qwen3VLModelOutputWithPast):
    pass


class Qwen3_5TextModel(Qwen3NextModel):
    config: Qwen3_5TextConfig

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__(config)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        # the hard coded `4` is for text, temporal, height and width.
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, past_key_values)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_mask = linear_attn_mask if self.config.layer_types[i] == "linear_attention" else causal_mask

            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Qwen3_5Model(Qwen3VLModel):
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]

    def get_video_features(
        self,
        **super_kwargs,
    ) -> tuple | BaseModelOutputWithPooling:
        # Same implementation as for images
        return super().get_video_features(**super_kwargs)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithPooling = self.visual(
            pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs
        )
        image_embeds = vision_output.pooler_output
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        vision_output.pooler_output = image_embeds

        return vision_output

    @auto_docstring
    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3_5ModelOutputWithPast:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithPooling = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_embeds = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithPooling = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_embeds = video_outputs.pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return Qwen3_5ModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )


class Qwen3_5ForCausalLM(Qwen3ForCausalLM):
    config: Qwen3_5TextConfig
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3_5TextModel(config)


class Qwen3_5ForSequenceClassification(GenericForSequenceClassification, Qwen3_5PreTrainedModel):
    config: Qwen3_5TextConfig


@dataclass
class Qwen3_5MTPOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    loss_0: torch.FloatTensor | None = None
    mtp_losses: list[torch.FloatTensor] | None = None


class Qwen3_5MTPModule(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

        import copy

        mtp_config = copy.deepcopy(config)
        mtp_config.layer_types = ["full_attention"]

        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(mtp_config, 0)])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3_5ForConditionalGeneration(Qwen3VLForConditionalGeneration):
    _keys_to_ignore_on_load_unexpected = []

    def __init__(self, config):
        super().__init__(config)
        self.mtp = Qwen3_5MTPModule(config.text_config)

    def get_video_features(
        self,
        **super_kwargs,
    ) -> tuple | BaseModelOutputWithPooling:
        return super().get_video_features(**super_kwargs)

    def get_image_features(
        self,
        **super_kwargs,
    ) -> tuple | BaseModelOutputWithPooling:
        return super().get_image_features(**super_kwargs)

    def forward_mtp(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        num_mtp_steps: int = 1,
        per_example_loss: bool = False,
        seq_lengths: list[int] | torch.Tensor | None = None,
        **kwargs,
    ) -> Qwen3_5MTPOutput:
        if labels is None:
            raise ValueError("labels must be provided to forward_mtp during MTP training.")

        # 1. Reconstruct inputs_embeds if not provided
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_outputs = self.model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            image_embeds = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_outputs = self.model.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
            video_embeds = video_outputs.pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        # 1.5 Detect packed / padding-free sequences
        is_packed = False
        packed_seq_lengths = None

        if seq_lengths is not None:
            packed_seq_lengths = [int(x) for x in seq_lengths]
            if len(packed_seq_lengths) > 1 or (len(packed_seq_lengths) == 1 and attention_mask is None):
                is_packed = True
        elif attention_mask is None and position_ids is not None:
            pos_1d = position_ids[0].view(-1) if position_ids.ndim >= 2 else position_ids.view(-1)
            zero_indices = (pos_1d == 0).nonzero().view(-1)
            if len(zero_indices) > 1:
                is_packed = True
                end_indices = torch.cat([zero_indices[1:], torch.tensor([pos_1d.numel()], device=pos_1d.device)])
                packed_seq_lengths = (end_indices - zero_indices).tolist()

        # 1.6 Compute 3D position ids for multimodal support if not provided
        if position_ids is None:
            position_ids = self.model.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        # 2. Run the base model to get base_hidden
        outputs = self.model(
            input_ids=None,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )
        base_hidden = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state

        # 3. Calculate loss_0 using base_hidden[:, :-1, :] and labels[:, 1:]
        # Use Cut Cross Entropy (Apple ml-cross-entropy)
        from cut_cross_entropy import linear_cross_entropy

        shift_hidden_0 = base_hidden[:, :-1, :].contiguous()
        shift_labels_0 = labels[:, 1:].contiguous()

        shift_hidden_0_flat = shift_hidden_0.view(-1, self.config.text_config.hidden_size)
        shift_labels_0_flat = shift_labels_0.view(-1)

        cce_impl = "torch_compile" if not shift_hidden_0_flat.is_cuda else "cce"
        reduction = "none" if per_example_loss else "mean"

        token_loss_0 = linear_cross_entropy(
            shift_hidden_0_flat,
            self.lm_head.weight,
            shift_labels_0_flat,
            ignore_index=-100,
            reduction=reduction,
            impl=cce_impl,
        )

        if per_example_loss:
            if is_packed and packed_seq_lengths is not None:
                per_example_losses_0 = []
                cur_start = 0
                for length in packed_seq_lengths:
                    cur_end = cur_start + length
                    slice_len = max(0, length - 1)
                    if slice_len > 0 and cur_start < shift_labels_0_flat.numel():
                        slice_end = min(cur_start + slice_len, shift_labels_0_flat.numel())
                        ex_labels = shift_labels_0_flat[cur_start:slice_end]
                        ex_token_loss = token_loss_0[cur_start:slice_end]
                        ex_mask = (ex_labels != -100).to(ex_token_loss.dtype)
                        num_valid = ex_mask.sum()
                        if num_valid > 0:
                            ex_loss = (ex_token_loss * ex_mask).sum() / num_valid
                        else:
                            ex_loss = torch.tensor(0.0, device=token_loss_0.device, dtype=token_loss_0.dtype)
                    else:
                        ex_loss = torch.tensor(0.0, device=token_loss_0.device, dtype=token_loss_0.dtype)
                    per_example_losses_0.append(ex_loss)
                    cur_start = cur_end
                loss_0 = torch.stack(per_example_losses_0)
            else:
                mask_0 = (shift_labels_0 != -100).to(token_loss_0.dtype)
                num_valid_0 = mask_0.sum(dim=-1)
                loss_0 = (token_loss_0.view(shift_labels_0.shape) * mask_0).sum(dim=-1) / num_valid_0.clamp(min=1)
                loss_0 = loss_0 * (num_valid_0 > 0).to(loss_0.dtype)
        else:
            loss_0 = token_loss_0

        # 4. Handle default/None position_ids expansion to 4D [4, batch_size, seq_len]
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            seq_len = inputs_embeds.shape[1]
            position_ids = torch.arange(seq_len, device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        # 5. Start MTP teacher forcing loop
        h_prev = base_hidden
        mtp_losses = []

        for k in range(1, num_mtp_steps + 1):
            if is_packed and packed_seq_lengths is not None:
                # Segment-aware MTP step for packed sequences
                num_examples = len(packed_seq_lengths)
                h_curr_list = []
                e_curr_list = []
                rotary_pos_list = []
                text_pos_list = []

                cur_h_start = 0
                cur_e_start = 0

                for i, length in enumerate(packed_seq_lengths):
                    # In h_prev, example i had length (length - (k - 1))
                    prev_len = max(0, length - (k - 1))
                    cur_len = max(0, length - k)

                    if cur_len > 0:
                        h_curr_i = h_prev[:, cur_h_start : cur_h_start + cur_len, :]
                        e_curr_i = inputs_embeds[:, cur_e_start + k : cur_e_start + length, :]
                        rotary_pos_i = position_ids[1:, :, cur_e_start + k : cur_e_start + length]
                        text_pos_i = torch.arange(cur_len, device=position_ids.device, dtype=torch.long).unsqueeze(0)

                        h_curr_list.append(h_curr_i)
                        e_curr_list.append(e_curr_i)
                        rotary_pos_list.append(rotary_pos_i)
                        text_pos_list.append(text_pos_i)

                    cur_h_start += prev_len
                    cur_e_start += length

                if not h_curr_list:
                    break

                h_curr = torch.cat(h_curr_list, dim=1)
                e_curr = torch.cat(e_curr_list, dim=1)
                rotary_position_ids_k = torch.cat(rotary_pos_list, dim=-1)
                text_position_ids_k = torch.cat(text_pos_list, dim=1)

                e_norm = self.mtp.pre_fc_norm_embedding(e_curr)
                h_norm = self.mtp.pre_fc_norm_hidden(h_curr)
                combined = torch.cat([e_norm, h_norm], dim=-1)
                hidden_states = self.mtp.fc(combined)

                causal_mask_k = create_causal_mask(
                    config=self.config.text_config,
                    inputs_embeds=hidden_states,
                    attention_mask=None,
                    past_key_values=None,
                    position_ids=text_position_ids_k,
                )

                position_embeddings_k = self.model.language_model.rotary_emb(hidden_states, rotary_position_ids_k)

                hidden_states = self.mtp.layers[0](
                    hidden_states,
                    position_embeddings=position_embeddings_k,
                    attention_mask=causal_mask_k,
                    position_ids=text_position_ids_k,
                )

                hidden_states = self.mtp.norm(hidden_states)

                # Compute loss_k for packed sequence
                h_pred_list = []
                y_target_list = []
                cur_m_start = 0
                cur_e_start = 0

                for length in packed_seq_lengths:
                    cur_len = max(0, length - k)
                    pred_len = max(0, length - k - 1)
                    if pred_len > 0:
                        h_pred_i = hidden_states[:, cur_m_start : cur_m_start + pred_len, :]
                        y_target_i = labels[:, cur_e_start + k + 1 : cur_e_start + length]
                        h_pred_list.append(h_pred_i)
                        y_target_list.append(y_target_i)
                    cur_m_start += cur_len
                    cur_e_start += length

                if h_pred_list:
                    h_pred = torch.cat(h_pred_list, dim=1)
                    y_target = torch.cat(y_target_list, dim=1)

                    shift_hidden_k_flat = h_pred.view(-1, self.config.text_config.hidden_size)
                    shift_labels_k_flat = y_target.view(-1)

                    token_loss_k = linear_cross_entropy(
                        shift_hidden_k_flat,
                        self.lm_head.weight,
                        shift_labels_k_flat,
                        ignore_index=-100,
                        reduction=reduction,
                        impl=cce_impl,
                    )

                    if per_example_loss:
                        per_example_losses_k = []
                        cur_p = 0
                        for length in packed_seq_lengths:
                            pred_len = max(0, length - k - 1)
                            if pred_len > 0 and cur_p < shift_labels_k_flat.numel():
                                ex_lbl = shift_labels_k_flat[cur_p : cur_p + pred_len]
                                ex_loss_tok = token_loss_k[cur_p : cur_p + pred_len]
                                ex_m = (ex_lbl != -100).to(ex_loss_tok.dtype)
                                num_v = ex_m.sum()
                                if num_v > 0:
                                    ex_l = (ex_loss_tok * ex_m).sum() / num_v
                                else:
                                    ex_l = torch.tensor(0.0, device=token_loss_k.device, dtype=token_loss_k.dtype)
                            else:
                                ex_l = torch.tensor(0.0, device=token_loss_k.device, dtype=token_loss_k.dtype)
                            per_example_losses_k.append(ex_l)
                            cur_p += pred_len
                        loss_k = torch.stack(per_example_losses_k)
                    else:
                        loss_k = token_loss_k
                else:
                    loss_k = (
                        torch.zeros(num_examples, device=base_hidden.device, dtype=base_hidden.dtype)
                        if per_example_loss
                        else torch.tensor(0.0, device=base_hidden.device, dtype=base_hidden.dtype)
                    )

                mtp_losses.append(loss_k)
                h_prev = hidden_states

            else:
                # Standard dense batched MTP step
                # a. Shift previous hidden states
                h_curr = h_prev[:, :-1, :].contiguous()
                # b. Shift ground-truth embeddings
                e_curr = inputs_embeds[:, k:, :].contiguous()

                # c. Normalize both, concatenate, and pass through MTP fc layer
                e_norm = self.mtp.pre_fc_norm_embedding(e_curr)
                h_norm = self.mtp.pre_fc_norm_hidden(h_curr)
                combined = torch.cat([e_norm, h_norm], dim=-1)
                hidden_states = self.mtp.fc(combined)

                # d. Safely slice position_ids and attention_mask
                position_ids_k = position_ids[..., k:]
                attention_mask_k = attention_mask[:, k:] if attention_mask is not None else None

                if position_ids_k.ndim == 3 and position_ids_k.shape[0] == 4:
                    text_position_ids_k = position_ids_k[0]
                    rotary_position_ids_k = position_ids_k[1:]
                else:
                    text_position_ids_k = None
                    rotary_position_ids_k = position_ids_k

                # Create causal mask for the current MTP step length (S - k)
                causal_mask_k = create_causal_mask(
                    config=self.config.text_config,
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask_k,
                    past_key_values=None,
                    position_ids=text_position_ids_k,
                )

                # e. Compute position embeddings, run through decoder layer and final norm
                position_embeddings_k = self.model.language_model.rotary_emb(hidden_states, rotary_position_ids_k)

                hidden_states = self.mtp.layers[0](
                    hidden_states,
                    position_embeddings=position_embeddings_k,
                    attention_mask=causal_mask_k,
                    position_ids=text_position_ids_k,
                )

                hidden_states = self.mtp.norm(hidden_states)

                # f. Compute loss_k
                shift_hidden_k = hidden_states[:, :-1, :].contiguous()
                shift_labels_k = labels[:, k + 1 :].contiguous()

                shift_hidden_k_flat = shift_hidden_k.view(-1, self.config.text_config.hidden_size)
                shift_labels_k_flat = shift_labels_k.view(-1)

                token_loss_k = linear_cross_entropy(
                    shift_hidden_k_flat,
                    self.lm_head.weight,
                    shift_labels_k_flat,
                    ignore_index=-100,
                    reduction=reduction,
                    impl=cce_impl,
                )

                if per_example_loss:
                    mask_k = (shift_labels_k != -100).to(token_loss_k.dtype)
                    num_valid_k = mask_k.sum(dim=-1)
                    loss_k = (token_loss_k.view(shift_labels_k.shape) * mask_k).sum(dim=-1) / num_valid_k.clamp(min=1)
                    loss_k = loss_k * (num_valid_k > 0).to(loss_k.dtype)
                else:
                    loss_k = token_loss_k
                mtp_losses.append(loss_k)

                # g. Update h_prev for the next loop
                h_prev = hidden_states

        # 6. Compute total loss as average of loss_0 and all mtp_losses
        if mtp_losses:
            total_loss = (loss_0 + sum(mtp_losses)) / (1 + len(mtp_losses))
        else:
            total_loss = loss_0

        return Qwen3_5MTPOutput(
            loss=total_loss,
            loss_0=loss_0,
            mtp_losses=mtp_losses,
        )


__all__ = [
    "Qwen3_5Config",
    "Qwen3_5TextConfig",
    "Qwen3_5VisionConfig",
    "Qwen3_5VisionModel",
    "Qwen3_5TextModel",
    "Qwen3_5Model",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForSequenceClassification",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5PreTrainedModel",
    "Qwen3_5MTPOutput",
    "Qwen3_5MTPModule",
]
