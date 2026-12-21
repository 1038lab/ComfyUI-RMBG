import torch
import torch.nn as nn
import torch.nn.functional as F


class FP8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, has_scale: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        if has_scale:
            self.register_buffer("weight_scale", torch.empty((out_features,), dtype=torch.float32))
        else:
            self.register_buffer("weight_scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype)
        if self.weight_scale is not None:
            w = w * self.weight_scale.to(dtype=x.dtype).unsqueeze(1)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def replace_linear_with_fp8(root: nn.Module, state_dict: dict, prefix: str = "") -> int:
    replaced = 0
    for name, child in list(root.named_children()):
        full_prefix = f"{prefix}{name}."
        weight_key = f"{full_prefix}weight"
        if isinstance(child, nn.Linear) and weight_key in state_dict and state_dict[weight_key].dtype == torch.float8_e4m3fn:
            has_bias = f"{full_prefix}bias" in state_dict
            has_scale = f"{full_prefix}weight_scale" in state_dict
            fp8_mod = FP8Linear(child.in_features, child.out_features, bias=has_bias, has_scale=has_scale)
            setattr(root, name, fp8_mod)
            replaced += 1
        else:
            replaced += replace_linear_with_fp8(child, state_dict, full_prefix)
    return replaced


def attach_block_offload(model: nn.Module, blocks: nn.ModuleList, exec_device: torch.device):
    block_param_ids = {id(p) for p in blocks.parameters()}
    block_buf_ids = {id(b) for b in blocks.buffers()}
    for m in model.modules():
        for pname, p in list(m._parameters.items()):
            if p is not None and id(p) not in block_param_ids:
                m._parameters[pname] = nn.Parameter(p.to(exec_device), requires_grad=p.requires_grad)
        for bname, b in list(m._buffers.items()):
            if b is not None and id(b) not in block_buf_ids:
                m._buffers[bname] = b.to(exec_device)

    handles = []

    def pre_hook(module, args):
        module.to(exec_device, non_blocking=True)
        return None

    def post_hook(module, args, output):
        module.to("cpu", non_blocking=True)
        return None

    for block in blocks:
        block.to("cpu")
        handles.append(block.register_forward_pre_hook(pre_hook))
        handles.append(block.register_forward_hook(post_hook))
    return handles
