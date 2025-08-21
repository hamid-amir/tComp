# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from fairseq import utils
from fairseq.models.transformer import TransformerConfig
from fairseq.modules import LayerNorm, MultiheadAttention
from fairseq.modules.fairseq_dropout import FairseqDropout
from fairseq.modules.quant_noise import quant_noise
from tcomp_utils import tcompConfig, tcompOutput_Enc, tcompOutput_Dec  # Added below by Hamidreza


# ------------ Added below by Hamidreza ------------
def output_builder(input_vector, output_mode):
    if output_mode is None:
        return None
    elif output_mode == "vector":
        return (input_vector,)
    elif output_mode == "norm":
        return (torch.norm(input_vector, dim=-1),)
    elif output_mode == "both":
        return ((torch.norm(input_vector, dim=-1), input_vector),)
    # elif output_mode == "distance_based":
    #     recomposed_vectors = torch.sum(input_vector, dim=-2, keepdim=True)
    #     importance_matrix = -torch.nn.functional.pairwise_distance(input_vector, recomposed_vectors, p=1)
    #     norm_y = torch.norm(recomposed_vectors, dim=-1, p=1)
    #     maxed = torch.maximum(torch.zeros(1, device=norm_y.device), norm_y + importance_matrix)
    #     return (maxed / (torch.sum(maxed, dim=-2, keepdim=True) + 1e-12),)
    

def output_builder2(input_vector_enc, input_vector_dec, output_mode):
    if output_mode is None:
        return None
    elif output_mode == "vector":
        return (((input_vector_enc), (input_vector_dec)),)
    elif output_mode == "norm":
        return (((torch.norm(input_vector_enc, dim=-1)), (torch.norm(input_vector_dec, dim=-1))),)
    elif output_mode == "both":
        return (((torch.norm(input_vector_enc, dim=-1), input_vector_enc), ((torch.norm(input_vector_dec, dim=-1), input_vector_dec))), )
    # elif output_mode == "distance_based":
    #     recomposed_vectors = torch.sum(input_vector, dim=-2, keepdim=True)
    #     importance_matrix = -torch.nn.functional.pairwise_distance(input_vector, recomposed_vectors, p=1)
    #     norm_y = torch.norm(recomposed_vectors, dim=-1, p=1)
    #     maxed = torch.maximum(torch.zeros(1, device=norm_y.device), norm_y + importance_matrix)
    #     return (maxed / (torch.sum(maxed, dim=-2, keepdim=True) + 1e-12),)
# ------------ Added above by Hamidreza ------------


class TransformerEncoderLayerBase(nn.Module):
    """Encoder layer block.

    In the original paper each operation (multi-head attention or FFN) is
    postprocessed with: `dropout -> add residual -> layernorm`. In the
    tensor2tensor code they suggest that learning is more robust when
    preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *cfg.encoder.normalize_before* to ``True``.

    Args:
        cfg (argparse.Namespace): parsed command-line arguments
    """

    def __init__(self, cfg, return_fc=False):
        super().__init__()
        self.cfg = cfg
        self.return_fc = return_fc
        self.embed_dim = cfg.encoder.embed_dim
        self.quant_noise = cfg.quant_noise.pq
        self.quant_noise_block_size = cfg.quant_noise.pq_block_size
        self.self_attn = self.build_self_attention(self.embed_dim, cfg)
        self.self_attn_layer_norm = LayerNorm(self.embed_dim, export=cfg.export)
        self.dropout_module = FairseqDropout(
            cfg.dropout, module_name=self.__class__.__name__
        )
        self.activation_fn = utils.get_activation_fn(activation=cfg.activation_fn)
        activation_dropout_p = cfg.activation_dropout
        if activation_dropout_p == 0:
            # for backwards compatibility with models that use cfg.relu_dropout
            activation_dropout_p = cfg.relu_dropout or 0
        self.activation_dropout_module = FairseqDropout(
            float(activation_dropout_p), module_name=self.__class__.__name__
        )
        self.normalize_before = cfg.encoder.normalize_before
        # print('encoder layer', self.normalize_before)
        # print(self.embed_dim, cfg.encoder.ffn_embed_dim)
        self.fc1 = self.build_fc1(
            self.embed_dim,
            cfg.encoder.ffn_embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )
        self.fc2 = self.build_fc2(
            cfg.encoder.ffn_embed_dim,
            self.embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )

        self.final_layer_norm = LayerNorm(self.embed_dim, export=cfg.export)

    def build_fc1(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(
            nn.Linear(input_dim, output_dim), p=q_noise, block_size=qn_block_size
        )

    def build_fc2(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(
            nn.Linear(input_dim, output_dim), p=q_noise, block_size=qn_block_size
        )

    def _get_fc_rank(self, remove_num: int) -> List[int]:
        f1_filter_param = []
        for i in range(self.fc1.out_features):
            f1_filter_param.append(
                torch.sum(torch.abs(self.fc1.weight[i]))
                + torch.sum(torch.abs(self.fc2.weight[:, i]))
                + torch.abs(self.fc1.bias[i])
            )
        return sorted(
            range(len(f1_filter_param)), key=lambda k: f1_filter_param[k], reverse=False
        )[0:remove_num]

    def _prune_fc_layer(self, remove_index: List[int]):
        new_fc1_weight = []
        new_fc1_bias = []
        for i in range(self.fc1.out_features):
            if i not in remove_index:
                new_fc1_weight.append(self.fc1.weight[i])
                new_fc1_bias.append(self.fc1.bias[i])

        new_fc1_weight = torch.stack(new_fc1_weight).detach()
        new_fc1_weight.requires_grad = True

        new_fc1_bias = torch.stack(new_fc1_bias).detach()
        new_fc1_bias.requires_grad = True

        self.fc1 = quant_noise(
            nn.Linear(self.fc1.in_features, self.fc1.out_features - len(remove_index)),
            p=self.quant_noise,
            block_size=self.quant_noise_block_size,
        )
        self.fc1.weight = torch.nn.Parameter(new_fc1_weight)
        self.fc1.bias = torch.nn.Parameter(new_fc1_bias)

        new_fc2_weight = []
        new_fc2_bias = []
        for i in range(self.fc2.in_features):
            if i not in remove_index:
                new_fc2_weight.append(self.fc2.weight[:, i])
        new_fc2_bias = self.fc2.bias.detach()

        new_fc2_weight = torch.stack(new_fc2_weight, dim=-1).detach()
        new_fc2_weight.requires_grad = True

        new_fc2_bias = self.fc2.bias.detach()
        new_fc2_bias.requires_grad = True

        self.fc2 = quant_noise(
            nn.Linear(self.fc2.in_features - len(remove_index), self.fc2.out_features),
            p=self.quant_noise,
            block_size=self.quant_noise_block_size,
        )
        self.fc2.weight = torch.nn.Parameter(new_fc2_weight)
        self.fc2.bias = torch.nn.Parameter(new_fc2_bias)

    def build_self_attention(self, embed_dim, cfg):
        return MultiheadAttention(
            embed_dim,
            cfg.encoder.attention_heads,
            dropout=cfg.attention_dropout,
            self_attention=True,
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
            xformers_att_config=cfg.encoder.xformers_att_config,
        )

    def residual_connection(self, x, residual):
        return residual + x

    def upgrade_state_dict_named(self, state_dict, name):
        """
        Rename layer norm states from `...layer_norms.0.weight` to
        `...self_attn_layer_norm.weight` and `...layer_norms.1.weight` to
        `...final_layer_norm.weight`
        """
        layer_norm_map = {"0": "self_attn_layer_norm", "1": "final_layer_norm"}
        for old, new in layer_norm_map.items():
            for m in ("weight", "bias"):
                k = "{}.layer_norms.{}.{}".format(name, old, m)
                if k in state_dict:
                    state_dict["{}.{}.{}".format(name, new, m)] = state_dict[k]
                    del state_dict[k]

    # ------------ Added below by Hamidreza ------------
    def bias_decomposer(self, bias, attribution_vectors, bias_decomp_type="absdot"):
        # Decomposes the input bias based on similarity to the attribution vectors
        # Args:
        #   bias: a bias vector (D)
        #   attribution_vectors: the attribution vectors from token j to i (b, i, j, all_head_size) , (B,S|T,S,D)

        if bias_decomp_type == "absdot":
            weights = torch.abs(torch.einsum("bskd,d->bsk", attribution_vectors, bias))  # (B,N,N)
        # elif bias_decomp_type == "abssim":
        #     weights = torch.abs(torch.nn.functional.cosine_similarity(attribution_vectors, bias, dim=-1))
        #     weights = (torch.norm(attribution_vectors, dim=-1) != 0) * weights
        # elif bias_decomp_type == "norm":
        #     weights = torch.norm(attribution_vectors, dim=-1)
        # elif bias_decomp_type == "equal":
        #     weights = (torch.norm(attribution_vectors, dim=-1) != 0) * 1.0
        # elif bias_decomp_type == "cls":
        #     weights = torch.zeros(attribution_vectors.shape[:-1], device=attribution_vectors.device)
        #     weights[:,:,0] = 1.0
        # elif bias_decomp_type == "dot":
        #     weights = torch.einsum("bskd,d->bsk", attribution_vectors, bias)
        # elif bias_decomp_type == "biastoken":
        #     attrib_shape = attribution_vectors.shape
        #     if attrib_shape[1] == attrib_shape[2]:
        #         attribution_vectors = torch.concat([attribution_vectors, torch.zeros((attrib_shape[0], attrib_shape[1], 1, attrib_shape[3]), device=attribution_vectors.device)], dim=-2)
        #     attribution_vectors[:,:,-1] = attribution_vectors[:,:,-1] + bias
        #     return attribution_vectors

        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-12)  # (B,N,N)
        weighted_bias = torch.matmul(weights.unsqueeze(dim=-1), bias.unsqueeze(dim=0))  # (B,N,N,1) * (1,D) -> (B,N,N,D)
        return attribution_vectors + weighted_bias  # (B,N,N,D)
    

    # TODO: compare this with L method for ln decomposition
    def ln_decomposer(self, attribution_vectors, pre_ln_states, gamma, beta, eps, include_biases=True, bias_decomp_type="absdot"):
        # Args:
            # attribution_vectors : (B,S,S,D)
            # pre_ln_states : (B,S,D)
        # mean = pre_ln_states.mean(-1, keepdim=True)  # (batch, seq_len, 1) m(y=Σy_j)
        # var = (pre_ln_states - mean).pow(2).mean(-1, keepdim=True).unsqueeze(dim=2)  # (batch, seq_len, 1, 1)  s(y)

        # each_mean = attribution_vectors.mean(-1, keepdim=True)  # (batch, seq_len, seq_len, 1) m(y_j)

        # normalized_layer = torch.div(attribution_vectors - each_mean,
        #                                  (var + eps) ** (1 / 2))  # (batch, seq_len, seq_len, all_head_size)

        # post_ln_layer = torch.einsum('bskd,d->bskd', normalized_layer,
        #                                  gamma)  # (batch, seq_len, seq_len, all_head_size)
        
        # if include_biases:
        #     return self.bias_decomposer(beta, post_ln_layer, bias_decomp_type=bias_decomp_type)
        # else:
        #     return post_ln_layer 

        mean = pre_ln_states.mean(-1, keepdim=True)  # (B,S,1)
        var = (pre_ln_states - mean).pow(2).mean(-1, keepdim=True).unsqueeze(dim=2)  # (B,S,1,1)

        D = attribution_vectors.shape[-1]
        L1 = torch.diag(gamma).to(attribution_vectors.device)  # (D,D)
        L2 = torch.full((D,D), -1/D).fill_diagonal_((D-1)/D).to(attribution_vectors.device)  # (D,D)
        L = torch.einsum('dt,tk->dk', L1, L2)  # (D,D)        

        post_ln = torch.einsum('dk,bstk->bstd', L, attribution_vectors)  # (B,S,S,D)
        post_ln = torch.div(post_ln, (var + eps) ** (1 / 2))  # (B,S,S,D)

        if include_biases:
            return self.bias_decomposer(beta, post_ln, bias_decomp_type='absdot')
        else:
            return post_ln
        

    def gelu_linear_approximation(self, intermediate_hidden_states, intermediate_output):
        import math
        def phi(x):
            return (1 + torch.erf(x / math.sqrt(2))) / 2.
        
        def normal_pdf(x):
            return torch.exp(-(x**2) / 2) / math.sqrt(2. * math.pi)

        def gelu_deriv(x):
            return phi(x)+x*normal_pdf(x)
        
        m = gelu_deriv(intermediate_hidden_states)
        b = intermediate_output - m * intermediate_hidden_states
        return m, b


    def gelu_decomposition(self, attribution_vectors, intermediate_hidden_states, intermediate_output, bias_decomp_type):
        m, b = self.gelu_linear_approximation(intermediate_hidden_states, intermediate_output)
        mx = attribution_vectors * m.unsqueeze(dim=-2)

        if bias_decomp_type == "absdot":
            weights = torch.abs(torch.einsum("bskl,bsl->bsk", mx, b))
        elif bias_decomp_type == "abssim":
            weights = torch.abs(torch.nn.functional.cosine_similarity(mx, b))
            weights = (torch.norm(mx, dim=-1) != 0) * weights
        elif bias_decomp_type == "norm":
            weights = torch.norm(mx, dim=-1)
        elif bias_decomp_type == "equal":
            weights = (torch.norm(mx, dim=-1) != 0) * 1.0
        elif bias_decomp_type == "cls":
            weights = torch.zeros(mx.shape[:-1], device=mx.device)
            weights[:,:,0] = 1.0

        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-12)
        weighted_bias = torch.einsum("bsl,bsk->bskl", b, weights)
        return mx + weighted_bias

    def gelu_zo_decomposition(self, attribution_vectors, intermediate_hidden_states, intermediate_output):
        m = intermediate_output / (intermediate_hidden_states + 1e-12)
        mx = attribution_vectors * m.unsqueeze(dim=-2)
        return mx
    
    def ffn_decomposer(self, 
                       attribution_vectors, # (B,S,S,D)
                       intermediate_hidden_states,  # (B,S,D)
                       intermediate_output,  # (B,S,D)
                       include_biases=True, 
                       approximation_type="GeLU_ZO", 
                       bias_decomp_type="absdot"):
        
        
        post_first_layer = torch.einsum("ld,bskd->bskl", self.fc1.weight, attribution_vectors)
        if include_biases:
            post_first_layer = self.bias_decomposer(self.fc1.bias, post_first_layer, bias_decomp_type=bias_decomp_type)

        if approximation_type == "ReLU":
            mask_for_gelu_approx = (intermediate_hidden_states > 0)
            post_act_first_layer = torch.einsum("bskl, bsl->bskl", post_first_layer, mask_for_gelu_approx)
            post_act_first_layer = post_first_layer * mask_for_gelu_approx.unsqueeze(dim=-2)
        elif approximation_type == "GeLU_LA":
            post_act_first_layer = self.gelu_decomposition(post_first_layer, intermediate_hidden_states, intermediate_output, bias_decomp_type=bias_decomp_type)
        elif approximation_type == "GeLU_ZO":
            post_act_first_layer = self.gelu_zo_decomposition(post_first_layer, intermediate_hidden_states, intermediate_output)

        post_second_layer = torch.einsum("bskl, dl->bskd", post_act_first_layer, self.fc2.weight)
        if include_biases:
            post_second_layer = self.bias_decomposer(self.fc2.bias, post_second_layer, bias_decomp_type=bias_decomp_type)

        return post_second_layer
    # ------------ Added above by Hamidreza ------------

    def forward(
        self,
        x: torch.Tensor,  # x^{l} , (S,B,D)
        attribution_vectors: Optional[torch.FloatTensor] = None,  # x_{i<=k}^{l} , (B,S,S,D) , Added by Hamidreza
        encoder_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        tcomp_config: Optional[tcompConfig] = None, # Added by Hamidreza
    ):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor): binary ByteTensor of shape
                `(batch, seq_len)` where padding elements are indicated by ``1``.
            attn_mask (ByteTensor): binary tensor of shape `(tgt_len, src_len)`,
                where `tgt_len` is the length of output and `src_len` is the
                length of input, though here both are equal to `seq_len`.
                `attn_mask[tgt_i, src_j] = 1` means that when calculating the
                embedding for `tgt_i`, we exclude (mask out) `src_j`. This is
                useful for strided self-attention.

        Returns:
            encoded output of shape `(seq_len, batch, embed_dim)`
        """
        # anything in original attn_mask = 1, becomes -1e8
        # anything in original attn_mask = 0, becomes 0
        # Note that we cannot use -inf here, because at some edge cases,
        # the attention weight (before softmax) for some padded element in query
        # will become -inf, which results in NaN in model parameters
        if attn_mask is not None:
            attn_mask = attn_mask.masked_fill(
                attn_mask.to(torch.bool), -1e8 if x.dtype == torch.float32 else -1e4
            )

        residual = x
        if self.normalize_before:
            x = self.self_attn_layer_norm(x)
        # ------------ Changed below by Hamidreza ------------
        self_attention_outputs = self.self_attn(
            query=x,
            key=x,
            value=x,
            attribution_vectors=attribution_vectors,  
            key_padding_mask=encoder_padding_mask,
            need_weights=False,
            attn_mask=attn_mask,
            tcomp_config=tcomp_config,
        )  
        x, _ = self_attention_outputs[:2]  # (S,B,D) 
        if tcomp_config:
            summed_weighted_layer, _, _, _ = self_attention_outputs[2:]  # (B,S,S,D) , z_{i<=k}^l
            residual_weighted_layer = summed_weighted_layer + attribution_vectors  # (B,S,S,D) , z+_{i<=k}^l
        # ------------ Changed above by Hamidreza ------------

        x = self.dropout_module(x)
        x = self.residual_connection(x, residual)
        # print('check_enc_tcomp1', residual_weighted_layer.sum(dim=2))
        # print('check_enc_x1', x.transpose(0,1))
        # print('-'*80)
        if not self.normalize_before:
            # ------------ Added below by Hamidreza ------------
            if tcomp_config:
                post_ln_layer = self.ln_decomposer(
                    attribution_vectors=residual_weighted_layer,
                    pre_ln_states=x.transpose(0,1),
                    gamma=self.self_attn_layer_norm.weight.data,
                    beta=self.self_attn_layer_norm.bias.data,
                    eps=self.self_attn_layer_norm.eps,
                    include_biases=tcomp_config.include_biases,
                    bias_decomp_type=tcomp_config.bias_decomp_type
                )  # (B,S,S,D) , z~_{i<=k}^l
            # ------------ Added above by Hamidreza ------------
            x = self.self_attn_layer_norm(x)
            # print('check_enc_tcomp2', post_ln_layer.sum(dim=2))
            # print('check_enc_x2', x.transpose(0,1))
            # print('-'*80)

        residual = x
        if self.normalize_before:
            x = self.final_layer_norm(x)
        # ------------ Changed below by Hamidreza ------------
        pre_act_hidden_states = self.fc1(x)
        x = self.activation_fn(pre_act_hidden_states)
        if tcomp_config:
            post_ffn_layer = self.ffn_decomposer(
                attribution_vectors=post_ln_layer,
                intermediate_hidden_states=pre_act_hidden_states.transpose(0,1),
                intermediate_output=x.transpose(0,1),
                approximation_type=tcomp_config.FFN_approx_type,
                include_biases=tcomp_config.include_biases,
                bias_decomp_type=tcomp_config.bias_decomp_type
            )  # (B,S,S,D) , z_FFN,{i<=k}^l
            pre_ln2_layer = post_ln_layer + post_ffn_layer  # (B,S,S,D) , z+_FFN,{i<=k}^l
        # ------------ Changed above by Hamidreza ------------
        x = self.activation_dropout_module(x)
        x = self.fc2(x)

        fc_result = x

        x = self.dropout_module(x)
        x = self.residual_connection(x, residual)
        # print('check_enc_tcomp3', pre_ln2_layer.sum(dim=2))
        # print('check_enc_x3', x.transpose(0,1))
        # print('-'*80)
        if not self.normalize_before:
            # ------------ Added below by Hamidreza ------------
            if tcomp_config:
                post_ln2_layer = self.ln_decomposer(
                    attribution_vectors=pre_ln2_layer,
                    pre_ln_states=x.transpose(0,1),
                    gamma=self.final_layer_norm.weight.data,
                    beta=self.final_layer_norm.bias.data,
                    eps=self.final_layer_norm.eps,
                    include_biases=tcomp_config.include_biases,
                    bias_decomp_type=tcomp_config.bias_decomp_type
                )  # (B,S,S,D) , x_{i<=k}^{l+1}
            # ------------ Added above by Hamidreza ------------
            x = self.final_layer_norm(x)
            # print('check_enc_tcomp4', post_ln2_layer.sum(dim=2))
            # print('check_enc_x4', x.transpose(0,1))
            # print('-'*80)

        # ------------ Added below by Hamidreza ------------
        if tcomp_config:
            new_outputs = tcompOutput_Enc(
                attention=output_builder(summed_weighted_layer, tcomp_config.output_enc_attention),  # z_{i<=k}^l
                res1=output_builder(residual_weighted_layer, tcomp_config.output_enc_res1),          # z+_{i<=k}^l
                LN1=output_builder(post_ln_layer, tcomp_config.output_enc_LN1),                      # z~_{i<=k}^l

                FFN=output_builder(post_ffn_layer, tcomp_config.output_enc_FFN),    # z_FFN,{i<=k}^l
                res2=output_builder(pre_ln2_layer, tcomp_config.output_enc_res2),   # z+_FFN,{i<=k}^l
                encoder=output_builder(post_ln2_layer, "both")                      # ||x_{i<=k}^{l+1}|| , x_{i<=k}^{l+1}
            )

            return (x, new_outputs)
        # ------------ Added above by Hamidreza ------------

        if self.return_fc and not torch.jit.is_scripting():
            return x, fc_result
        return x


# backward compatible with the legacy argparse format
class TransformerEncoderLayer(TransformerEncoderLayerBase):
    def __init__(self, args):
        super().__init__(TransformerConfig.from_namespace(args))
        self.args = args

    def build_self_attention(self, embed_dim, args):
        return super().build_self_attention(
            embed_dim, TransformerConfig.from_namespace(args)
        )


class TransformerDecoderLayerBase(nn.Module):
    """Decoder layer block.

    In the original paper each operation (multi-head attention, encoder
    attention or FFN) is postprocessed with: `dropout -> add residual ->
    layernorm`. In the tensor2tensor code they suggest that learning is more
    robust when preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *cfg.decoder.normalize_before* to ``True``.

    Args:
        args (argparse.Namespace): parsed command-line arguments
        no_encoder_attn (bool, optional): whether to attend to encoder outputs
            (default: False).
    """

    def __init__(
        self, cfg, no_encoder_attn=False, add_bias_kv=False, add_zero_attn=False
    ):
        super().__init__()
        self.embed_dim = cfg.decoder.embed_dim
        self.dropout_module = FairseqDropout(
            cfg.dropout, module_name=self.__class__.__name__
        )
        self.quant_noise = cfg.quant_noise.pq
        self.quant_noise_block_size = cfg.quant_noise.pq_block_size

        self.cross_self_attention = cfg.cross_self_attention

        self.self_attn = self.build_self_attention(
            self.embed_dim,
            cfg,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
        )
        self.attn_ln = (
            LayerNorm(self.embed_dim)
            if utils.safe_getattr(cfg, "scale_attn", False)
            else None
        )
        self.nh = self.self_attn.num_heads
        self.head_dim = self.self_attn.head_dim
        scale_heads = utils.safe_getattr(cfg, "scale_heads", False)
        self.c_attn = (
            nn.Parameter(torch.ones((self.nh,)), requires_grad=True)
            if scale_heads
            else None
        )

        self.activation_fn = utils.get_activation_fn(activation=cfg.activation_fn)
        activation_dropout_p = cfg.activation_dropout
        if activation_dropout_p == 0:
            # for backwards compatibility with models that use cfg.relu_dropout
            activation_dropout_p = cfg.relu_dropout or 0
        self.activation_dropout_module = FairseqDropout(
            float(activation_dropout_p), module_name=self.__class__.__name__
        )
        self.normalize_before = cfg.decoder.normalize_before

        self.self_attn_layer_norm = LayerNorm(self.embed_dim, export=cfg.export)

        if no_encoder_attn:
            self.encoder_attn = None
            self.encoder_attn_layer_norm = None
        else:
            self.encoder_attn = self.build_encoder_attention(self.embed_dim, cfg)
            self.encoder_attn_layer_norm = LayerNorm(self.embed_dim, export=cfg.export)

        self.ffn_layernorm = (
            LayerNorm(cfg.decoder.ffn_embed_dim)
            if utils.safe_getattr(cfg, "scale_fc", False)
            else None
        )
        self.w_resid = (
            nn.Parameter(
                torch.ones(
                    self.embed_dim,
                ),
                requires_grad=True,
            )
            if utils.safe_getattr(cfg, "scale_resids", False)
            else None
        )

        self.fc1 = self.build_fc1(
            self.embed_dim,
            cfg.decoder.ffn_embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )
        self.fc2 = self.build_fc2(
            cfg.decoder.ffn_embed_dim,
            self.embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )

        self.final_layer_norm = LayerNorm(self.embed_dim, export=cfg.export)
        self.need_attn = True

        self.onnx_trace = False

    def build_fc1(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(nn.Linear(input_dim, output_dim), q_noise, qn_block_size)

    def build_fc2(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(nn.Linear(input_dim, output_dim), q_noise, qn_block_size)

    def build_self_attention(
        self, embed_dim, cfg, add_bias_kv=False, add_zero_attn=False
    ):
        return MultiheadAttention(
            embed_dim,
            cfg.decoder.attention_heads,
            dropout=cfg.attention_dropout,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
            self_attention=not cfg.cross_self_attention,
            is_decoder=True,  # Added by Hamidreza
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
            xformers_att_config=cfg.decoder.xformers_att_config,
        )

    def build_encoder_attention(self, embed_dim, cfg):
        return MultiheadAttention(
            embed_dim,
            cfg.decoder.attention_heads,
            kdim=cfg.encoder.embed_dim,
            vdim=cfg.encoder.embed_dim,
            dropout=cfg.attention_dropout,
            is_decoder=True,  # Added by Hamidreza
            encoder_decoder_attention=True,
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
            xformers_att_config=cfg.encoder.xformers_att_config,
        )

    def prepare_for_onnx_export_(self):
        self.onnx_trace = True

    def residual_connection(self, x, residual):
        return residual + x

    # ------------ Added below by Hamidreza ------------
    def bias_decomposer2(self, bias, attribution_vectors_enc, attribution_vectors_dec, bias_decomp_type="absdot"):
        # Decomposes the input bias based on similarity to the attribution vectors
        # Args:
        #   bias: a bias vector (D)
        #   attribution_vectors_enc: (B,T,S,D)
        #   attribution_vectors_dec: (B,T,T,D)

        if bias_decomp_type == "absdot":
            weights_enc = torch.abs(torch.einsum("btsd,d->bts", attribution_vectors_enc, bias))  # (B,T,S)
            weights_dec = torch.abs(torch.einsum("btkd,d->btk", attribution_vectors_dec, bias))  # (B,T,T)
        # elif bias_decomp_type == "abssim":
        #     weights = torch.abs(torch.nn.functional.cosine_similarity(attribution_vectors, bias, dim=-1))
        #     weights = (torch.norm(attribution_vectors, dim=-1) != 0) * weights
        # elif bias_decomp_type == "norm":
        #     weights = torch.norm(attribution_vectors, dim=-1)
        # elif bias_decomp_type == "equal":
        #     weights = (torch.norm(attribution_vectors, dim=-1) != 0) * 1.0
        # elif bias_decomp_type == "cls":
        #     weights = torch.zeros(attribution_vectors.shape[:-1], device=attribution_vectors.device)
        #     weights[:,:,0] = 1.0
        # elif bias_decomp_type == "dot":
        #     weights = torch.einsum("bskd,d->bsk", attribution_vectors, bias)
        # elif bias_decomp_type == "biastoken":
        #     attrib_shape = attribution_vectors.shape
        #     if attrib_shape[1] == attrib_shape[2]:
        #         attribution_vectors = torch.concat([attribution_vectors, torch.zeros((attrib_shape[0], attrib_shape[1], 1, attrib_shape[3]), device=attribution_vectors.device)], dim=-2)
        #     attribution_vectors[:,:,-1] = attribution_vectors[:,:,-1] + bias
        #     return attribution_vectors

        weights_enc = weights_enc / ((weights_enc.sum(dim=-1, keepdim=True) + 1e-12) + (weights_dec.sum(dim=-1, keepdim=True) + 1e-12))   # (B,T,S)
        weights_dec = weights_dec / ((weights_enc.sum(dim=-1, keepdim=True) + 1e-12) + (weights_dec.sum(dim=-1, keepdim=True) + 1e-12))   # (B,T,T)
        weighted_bias_enc = torch.matmul(weights_enc.unsqueeze(dim=-1), bias.unsqueeze(dim=0))  # (B,T,S,1) * (1,D) -> (B,T,S,D)
        weighted_bias_dec = torch.matmul(weights_dec.unsqueeze(dim=-1), bias.unsqueeze(dim=0))  # (B,T,T,1) * (1,D) -> (B,T,T,D)
        return attribution_vectors_enc + weighted_bias_enc, attribution_vectors_dec + weighted_bias_dec  # (B,T,S,D) , (B,T,T,D)
    

    def ln_decomposer2(self, attribution_vectors_enc, attribution_vectors_dec, pre_ln_states, gamma, beta, eps, include_biases=True, bias_decomp_type="absdot"):
        # Args:
            # attribution_vectors_enc : (B,T,S,D)
            # attribution_vectors_dec : (B,T,T,D)
            # pre_ln_states : (B,T,D)
        mean = pre_ln_states.mean(-1, keepdim=True)  # (B,T,1)
        var = (pre_ln_states - mean).pow(2).mean(-1, keepdim=True).unsqueeze(dim=2)  # (B,T,1,1)

        D = attribution_vectors_enc.shape[-1]
        L1 = torch.diag(gamma).to(attribution_vectors_enc.device)  # (D,D)
        L2 = torch.full((D,D), -1/D).fill_diagonal_((D-1)/D).to(attribution_vectors_enc.device)  # (D,D)
        L = torch.einsum('dt,tk->dk', L1, L2)  # (D,D)

        post_ln_layer_enc = torch.einsum('dk,btsk->btsd', L, attribution_vectors_enc)  # (B,T,S,D) , I'm not sure about this!!!
        # post_ln_layer_enc = torch.einsum('btsd,dk->btsk', attribution_vectors_enc, L)
        post_ln_layer_enc = torch.div(post_ln_layer_enc, (var + eps) ** (1 / 2))       # (B,T,S,D)

        post_ln_layer_dec = torch.einsum('dk,btqk->btqd', L, attribution_vectors_dec)  # (B,T,T,D) , I'm not sure about this!!!
        # post_ln_layer_dec = torch.einsum('btqd,dk->btqk', attribution_vectors_enc, L)
        post_ln_layer_dec = torch.div(post_ln_layer_dec, (var + eps) ** (1 / 2))       # (B,T,T,D)
        
        
        if include_biases:
            return self.bias_decomposer2(beta, post_ln_layer_enc, post_ln_layer_dec, bias_decomp_type=bias_decomp_type)
        else:
            return post_ln_layer_enc, post_ln_layer_dec
        

    # TODO: we have relu not gelu!
    def gelu_zo_decomposition(self, 
                              attribution_vectors,         # (B,T,S|T,D)
                              intermediate_hidden_states,  # (B,T,D)
                              intermediate_output):        # (B,T,D)
        
        m = intermediate_output / (intermediate_hidden_states + 1e-12)
        mx = attribution_vectors * m.unsqueeze(dim=-2)  # (B,T,S|T,D)
        return mx
    
    # TODO: add IG
    def ffn_decomposer2(self, 
                       attribution_vectors_enc,     # (B,T,S,D)
                       attribution_vectors_dec,     # (B,T,T,D)
                       intermediate_hidden_states,  # (B,T,D)
                       intermediate_output,         # (B,T,D)
                       include_biases=True, 
                       approximation_type="GeLU_ZO", 
                       bias_decomp_type="absdot"):
        
        post_first_layer_enc = torch.einsum("ld,btsd->btsl", self.fc1.weight, attribution_vectors_enc)
        post_first_layer_dec = torch.einsum("ld,btkd->btkl", self.fc1.weight, attribution_vectors_dec)
        if include_biases:
            post_first_layer_enc, post_first_layer_dec = self.bias_decomposer2(self.fc1.bias, 
                                                                               post_first_layer_enc, 
                                                                               post_first_layer_dec, 
                                                                               bias_decomp_type=bias_decomp_type)

        # if approximation_type == "ReLU":
        #     mask_for_gelu_approx = (intermediate_hidden_states > 0)
        #     post_act_first_layer = torch.einsum("bskl, bsl->bskl", post_first_layer, mask_for_gelu_approx)
        #     post_act_first_layer = post_first_layer * mask_for_gelu_approx.unsqueeze(dim=-2)
        # elif approximation_type == "GeLU_LA":
        #     post_act_first_layer = self.gelu_decomposition(post_first_layer, intermediate_hidden_states, intermediate_output, bias_decomp_type=bias_decomp_type)
        # elif approximation_type == "GeLU_ZO":
        post_act_first_layer_enc = self.gelu_zo_decomposition(post_first_layer_enc, intermediate_hidden_states, intermediate_output)
        post_act_first_layer_dec = self.gelu_zo_decomposition(post_first_layer_dec, intermediate_hidden_states, intermediate_output)

        post_second_layer_enc = torch.einsum("btsl, dl->btsd", post_act_first_layer_enc, self.fc2.weight)
        post_second_layer_dec = torch.einsum("btkl, dl->btkd", post_act_first_layer_dec, self.fc2.weight)
        if include_biases:
            post_second_layer_enc, post_second_layer_dec = self.bias_decomposer2(self.fc2.bias, 
                                                      post_second_layer_enc, 
                                                      post_second_layer_dec,
                                                      bias_decomp_type=bias_decomp_type)

        return post_second_layer_enc, post_second_layer_dec
    # ------------ Added above by Hamidreza ------------

    def forward(
        self,
        x,  # y^{l} , (T,B,D)
        encoder_out: Optional[torch.Tensor] = None,  # x^{L+1} , (S,B,D)
        encoder_padding_mask: Optional[torch.Tensor] = None,
        incremental_state: Optional[Dict[str, Dict[str, Optional[Tensor]]]] = None,
        encoder_attributions: Optional[torch.FloatTensor] = None,  # y_{i<=e}^{l} , (B,T,S,D) , Added by Hamidreza
        decoder_attributions: Optional[torch.FloatTensor] = None,  # y_{i<=d}^{l} , (B,T,T,D) , Added by Hamidreza
        encoder_final_output_attribution_vectors: Optional[torch.FloatTensor] = None,   # x_{i<=k}^{L+1} , (B,S,S,D) , Added by Hamidreza 
        prev_self_attn_state: Optional[List[torch.Tensor]] = None,
        prev_attn_state: Optional[List[torch.Tensor]] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
        self_attn_padding_mask: Optional[torch.Tensor] = None,
        need_attn: bool = False,
        need_head_weights: bool = False,
        tcomp_config: Optional[tcompConfig] = None, # Added by Hamidreza
    ):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor, optional): binary
                ByteTensor of shape `(batch, src_len)` where padding
                elements are indicated by ``1``.
            need_attn (bool, optional): return attention weights
            need_head_weights (bool, optional): return attention weights
                for each head (default: return average over heads).

        Returns:
            encoded output of shape `(seq_len, batch, embed_dim)`
        """
        if need_head_weights:
            need_attn = True

        residual = x
        if self.normalize_before:
            x = self.self_attn_layer_norm(x)
        if prev_self_attn_state is not None:
            prev_key, prev_value = prev_self_attn_state[:2]
            saved_state: Dict[str, Optional[Tensor]] = {
                "prev_key": prev_key,
                "prev_value": prev_value,
            }
            if len(prev_self_attn_state) >= 3:
                saved_state["prev_key_padding_mask"] = prev_self_attn_state[2]
            assert incremental_state is not None
            self.self_attn._set_input_buffer(incremental_state, saved_state)
        _self_attn_input_buffer = self.self_attn._get_input_buffer(incremental_state)
        if self.cross_self_attention and not (
            incremental_state is not None
            and _self_attn_input_buffer is not None
            and "prev_key" in _self_attn_input_buffer
        ):
            if self_attn_mask is not None:
                assert encoder_out is not None
                self_attn_mask = torch.cat(
                    (x.new_zeros(x.size(0), encoder_out.size(0)), self_attn_mask), dim=1
                )
            if self_attn_padding_mask is not None:
                if encoder_padding_mask is None:
                    assert encoder_out is not None
                    encoder_padding_mask = self_attn_padding_mask.new_zeros(
                        encoder_out.size(1), encoder_out.size(0)
                    )
                self_attn_padding_mask = torch.cat(
                    (encoder_padding_mask, self_attn_padding_mask), dim=1
                )
            assert encoder_out is not None
            y = torch.cat((encoder_out, x), dim=0)
        else:
            y = x

        # ------------ Changed below by Hamidreza ------------
        self_attention_outputs = self.self_attn(
            query=x,
            key=y,
            value=y,
            encoder_attributions=encoder_attributions,
            decoder_attributions=decoder_attributions,
            key_padding_mask=self_attn_padding_mask,
            incremental_state=incremental_state,
            need_weights=False,
            attn_mask=self_attn_mask,
            tcomp_config=tcomp_config
        ) 
        x, _ = self_attention_outputs[:2]  # (T,B,D) , z_{s}^l
        if tcomp_config:
            _, summed_weighted_layer_enc, summed_weighted_layer_dec, _ = self_attention_outputs[2:]  # (B,T,S,D) , z_{s}{i<=e}^l , (B,T,T,D) , z_{s}{i<=d}^l  
            residual_weighted_layer_enc = summed_weighted_layer_enc + encoder_attributions  # (B,T,S,D) , z+_{s}{i<=e}^l
            residual_weighted_layer_dec = summed_weighted_layer_dec + decoder_attributions  # (B,T,T,D) , z+_{s}{i<=d}^l
        # ------------ Changed above by Hamidreza ------------

        if self.c_attn is not None:
            tgt_len, bsz = x.size(0), x.size(1)
            x = x.view(tgt_len, bsz, self.nh, self.head_dim)
            x = torch.einsum("tbhd,h->tbhd", x, self.c_attn)
            x = x.reshape(tgt_len, bsz, self.embed_dim)
        if self.attn_ln is not None:
            x = self.attn_ln(x)
        x = self.dropout_module(x)
        x = self.residual_connection(x, residual)  # (T,B,D) , z+_{s}^l
        if not self.normalize_before:
            # ------------ Added below by Hamidreza ------------
            if tcomp_config:
                post_ln_layer_enc, post_ln_layer_dec = self.ln_decomposer2(
                    attribution_vectors_enc=residual_weighted_layer_enc,
                    attribution_vectors_dec=residual_weighted_layer_dec,
                    pre_ln_states=x.transpose(0,1),
                    gamma=self.self_attn_layer_norm.weight.data,
                    beta=self.self_attn_layer_norm.bias.data,
                    eps=self.self_attn_layer_norm.eps,
                    include_biases=tcomp_config.include_biases,
                    bias_decomp_type=tcomp_config.bias_decomp_type
                )  # (B,T,S,D) , z~_{s}{i<=e}^l , (B,T,T,D) , z~_{s}{i<=d}^l
            # ------------ Added above by Hamidreza ------------
            x = self.self_attn_layer_norm(x)  # (T,B,D) , z~_{s}^l
            # print('check_dec_tcomp1', post_ln_layer_enc.sum(dim=2) + post_ln_layer_dec.sum(dim=2))
            # print('check_dec_x1', x.transpose(0,1))
            # print('-'*80)

        if self.encoder_attn is not None and encoder_out is not None:
            residual = x
            if self.normalize_before:
                x = self.encoder_attn_layer_norm(x)
            if prev_attn_state is not None:
                prev_key, prev_value = prev_attn_state[:2]
                saved_state: Dict[str, Optional[Tensor]] = {
                    "prev_key": prev_key,
                    "prev_value": prev_value,
                }
                if len(prev_attn_state) >= 3:
                    saved_state["prev_key_padding_mask"] = prev_attn_state[2]
                assert incremental_state is not None
                self.encoder_attn._set_input_buffer(incremental_state, saved_state)

            # ------------ Changed below by Hamidreza ------------
            encoder_attention_outputs = self.encoder_attn(
                query=x,
                key=encoder_out,
                value=encoder_out,
                encoder_final_output_attribution_vectors=encoder_final_output_attribution_vectors,
                key_padding_mask=encoder_padding_mask,
                incremental_state=incremental_state,
                static_kv=True,
                need_weights=need_attn or (not self.training and self.need_attn),
                need_head_weights=need_head_weights,
                tcomp_config=tcomp_config
            ) 
            x, attn = encoder_attention_outputs[:2]  # (T,B,D) z_{c}^l , None | (H,B,T,S)  attn has value only in the last layer
            if tcomp_config:
                _, _, _, summed_weighted_layer = encoder_attention_outputs[2:]  # (B,T,S,D) , z_{c}{i<=e}^l
                pre_ln2_layer_enc = summed_weighted_layer + post_ln_layer_enc   # (B,T,S,D) , z+_{c}{i<=e}^l
                pre_ln2_layer_dec = post_ln_layer_dec  # (B,T,T,D) , z+_{c}{i<=d}^l
            # ------------ Changed above by Hamidreza ------------

            x = self.dropout_module(x)
            x = self.residual_connection(x, residual)  # (T,B,D) , z+_{c}^l 
            if not self.normalize_before:
                # ------------ Added below by Hamidreza ------------
                if tcomp_config:
                    post_ln2_layer_enc, post_ln2_layer_dec = self.ln_decomposer2(
                        attribution_vectors_enc=pre_ln2_layer_enc,
                        attribution_vectors_dec=pre_ln2_layer_dec,
                        pre_ln_states=x.transpose(0,1),
                        gamma=self.encoder_attn_layer_norm.weight.data,
                        beta=self.encoder_attn_layer_norm.bias.data,
                        eps=self.encoder_attn_layer_norm.eps,
                        include_biases=tcomp_config.include_biases,
                        bias_decomp_type=tcomp_config.bias_decomp_type
                    )  # (B,T,S,D) , z~_{c}{i<=e}^l , (B,T,T,D) , z~_{c}{i<=d}^l
                # ------------ Added above by Hamidreza ------------
                x = self.encoder_attn_layer_norm(x)  # (T,B,D) , z~_{c}^l
                # print('check_dec_tcomp2', post_ln2_layer_enc.sum(dim=2) + post_ln2_layer_dec.sum(dim=2))
                # print('check_dec_x2', x.transpose(0,1))
                # print('-'*80)

        residual = x
        if self.normalize_before:
            x = self.final_layer_norm(x)

        # ------------ Changed below by Hamidreza ------------
        pre_act_hidden_states = self.fc1(x)
        x = self.activation_fn(pre_act_hidden_states)
        if tcomp_config:
            post_ffn_layer_enc, post_ffn_layer_dec = self.ffn_decomposer2(
                attribution_vectors_enc=post_ln2_layer_enc,
                attribution_vectors_dec=post_ln2_layer_dec,
                intermediate_hidden_states=pre_act_hidden_states.transpose(0,1),
                intermediate_output=x.transpose(0,1),
                approximation_type=tcomp_config.FFN_approx_type,
                include_biases=tcomp_config.include_biases,
                bias_decomp_type=tcomp_config.bias_decomp_type
            )  # (B,T,S,D) , z_FFN,{i<=e}^l , (B,T,T,D) , z_FFN,{i<=d}^l
            pre_ln3_layer_enc = post_ln2_layer_enc + post_ffn_layer_enc  # (B,T,S,D) , z+_FFN,{i<=e}^l
            pre_ln3_layer_dec = post_ln2_layer_dec + post_ffn_layer_dec  # (B,T,T,D) , z+_FFN,{i<=d}^l
        # ------------ Changed above by Hamidreza ------------

        x = self.activation_dropout_module(x)
        if self.ffn_layernorm is not None:
            x = self.ffn_layernorm(x)
        x = self.fc2(x)  # (T,B,D) , z_FFN^l
        x = self.dropout_module(x)
        if self.w_resid is not None:
            residual = torch.mul(self.w_resid, residual)
        x = self.residual_connection(x, residual)  # (T,B,D) , z+_FFN^l
        # print('check_dec_tcomp3', post_ffn_layer_enc.sum(dim=2) + post_ffn_layer_dec.sum(dim=2))
        # print('check_dec_x3', x.transpose(0,1))
        # print('-'*80)
        if not self.normalize_before:
            # ------------ Added below by Hamidreza ------------
            if tcomp_config:
                post_ln3_layer_enc, post_ln3_layer_dec = self.ln_decomposer2(
                    attribution_vectors_enc=pre_ln3_layer_enc,
                    attribution_vectors_dec=pre_ln3_layer_dec,
                    pre_ln_states=x.transpose(0,1),
                    gamma=self.final_layer_norm.weight.data,
                    beta=self.final_layer_norm.bias.data,
                    eps=self.final_layer_norm.eps,
                    include_biases=tcomp_config.include_biases,
                    bias_decomp_type=tcomp_config.bias_decomp_type
                )  # (B,T,S,D) , y_{i<=e}^{l+1} , (B,T,T,D) , y_{i<=d}^{l+1}
            # ------------ Added above by Hamidreza ------------
            x = self.final_layer_norm(x)  # (B,T,D) , y_^{l+1}
            # print('check_dec_tcomp4', post_ln3_layer_enc.sum(dim=2) + post_ln3_layer_dec.sum(dim=2))
            # print('check_dec_x4', x.transpose(0,1))
            # print('-'*80)

        # ------------ Added below by Hamidreza ------------
        if tcomp_config:
            new_outputs = tcompOutput_Dec(
                self_attention=output_builder2(summed_weighted_layer_enc, summed_weighted_layer_dec, tcomp_config.output_dec_self_attention),  # z_{s}{i<=e}^l , z_{s}{i<=d}^l
                res1=output_builder2(residual_weighted_layer_enc, residual_weighted_layer_dec, tcomp_config.output_dec_res1),  # z+_{s}{i<=e}^l , z+_{s}{i<=d}^l
                LN1=output_builder2(post_ln_layer_enc, post_ln_layer_dec, tcomp_config.output_dec_LN1),                        # z~_{s}{i<=e}^l , z~_{s}{i<=e}^l

                cross_attention=output_builder2(summed_weighted_layer, None, tcomp_config.output_dec_cross_attention),         # z_{c}{i<=e}^l , z_{c}{i<=d}^l=None
                res2=output_builder2(pre_ln2_layer_enc, pre_ln2_layer_dec, tcomp_config.output_dec_res2),    # z+_{c}{i<=e}^l , z+_{c}{i<=d}^l
                LN2=output_builder2(post_ln2_layer_enc, post_ln2_layer_dec, tcomp_config.output_dec_LN2),    # z~_{c}{i<=e}^l , z~_{c}{i<=d}^l

                FFN=output_builder2(post_ffn_layer_enc, post_ffn_layer_dec, tcomp_config.output_dec_FFN),    # z_FFN,{i<=e}^l , z_FFN,{i<=d}^l
                res3=output_builder2(pre_ln3_layer_enc, pre_ln3_layer_dec, tcomp_config.output_dec_res3),    # z+_FFN,{i<=e}^l , z+_FFN,{i<=d}^l
                decoder=output_builder2(post_ln3_layer_enc, post_ln3_layer_dec, "both")                        # y_{i<=e}^{l+1} , y_{i<=d}^{l+1}
            )

            return (x, attn, new_outputs)
        # ------------ Added above by Hamidreza ------------
        
        if self.onnx_trace and incremental_state is not None:
            saved_state = self.self_attn._get_input_buffer(incremental_state)
            assert saved_state is not None
            if self_attn_padding_mask is not None:
                self_attn_state = [
                    saved_state["prev_key"],
                    saved_state["prev_value"],
                    saved_state["prev_key_padding_mask"],
                ]
            else:
                self_attn_state = [saved_state["prev_key"], saved_state["prev_value"]]
            return x, attn, self_attn_state
        return x, attn, None

    def make_generation_fast_(self, need_attn: bool = False, **kwargs):
        self.need_attn = need_attn


# backward compatible with the legacy argparse format
class TransformerDecoderLayer(TransformerDecoderLayerBase):
    def __init__(
        self, args, no_encoder_attn=False, add_bias_kv=False, add_zero_attn=False
    ):
        super().__init__(
            TransformerConfig.from_namespace(args),
            no_encoder_attn=no_encoder_attn,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
        )
        self.args = args

    def build_self_attention(
        self, embed_dim, args, add_bias_kv=False, add_zero_attn=False
    ):
        return super().build_self_attention(
            embed_dim,
            TransformerConfig.from_namespace(args),
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
        )

    def build_encoder_attention(self, embed_dim, args):
        return super().build_encoder_attention(
            embed_dim,
            TransformerConfig.from_namespace(args),
        )
