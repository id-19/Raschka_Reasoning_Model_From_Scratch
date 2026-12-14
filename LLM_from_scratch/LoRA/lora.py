import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALayer(nn.Module):
    def __init__(self, d_in, d_out, r, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.randn(d_in, r) / (d_in ** 0.5)) 
        self.B = nn.Parameter(torch.zeros(r, d_out))
        self.rank = r
        self.alpha = alpha

    def forward(self, x):
        # print(x.shape)
        return self.alpha / self.rank * (x @ self.A @ self.B)
    
class LinearWithLoRA(nn.Module):
    def __init__(self, linear:nn.Linear, rank, alpha):
        super().__init__()
        self.lin_layer = linear
        self.d_out, self.d_in = linear.weight.shape # Reverse order
        self.rank = rank
        self.alpha = alpha
        self.LoRA = LoRALayer(self.d_in, self.d_out, rank, alpha)

    def forward(self, x):
        return self.lin_layer(x) + self.LoRA(x)

def replace_linear_with_lora(model, rank, alpha):
      for name, module in model.named_children():
          if isinstance(module, torch.nn.Linear):
              setattr(model, name, LinearWithLoRA(module, rank, alpha).to(module.weight.device))
          else:
              replace_linear_with_lora(module, rank, alpha)
