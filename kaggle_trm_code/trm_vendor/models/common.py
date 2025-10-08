import torch

def trunc_normal_init_(tensor: torch.Tensor, std: float = 1.0):
    # Simple truncated normal init (~LeCun-like) around 0
    with torch.no_grad():
        return tensor.normal_(mean=0.0, std=std).clamp_(-2 * std, 2 * std)

