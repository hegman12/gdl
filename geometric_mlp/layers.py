import torch
import torch.nn as nn
from .algebra.algebra import get_algebra

class GeometricLinear(nn.Module):
    """
    A Geometric Algebra Linear Layer. It performs a linear transformation
    on a sequence of multivectors.
    y_j = sum_i(W_ij * x_i) + b_j
    """
    def __init__(self, in_features: int, out_features: int, algebra_name: str = 'cl2'):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        algebra_info = get_algebra(algebra_name)
        self.algebra_dim = algebra_info["dim"]
        self.geo_prod = algebra_info["product_mv_mv"]

        # Weights are learnable multivectors
        self.weight = nn.Parameter(torch.randn(out_features, in_features, self.algebra_dim) * 0.02)
        # Bias is a learnable multivector
        self.bias = nn.Parameter(torch.zeros(out_features, self.algebra_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input multivectors. Shape (batch_size, in_features, algebra_dim).
        
        Returns:
            torch.Tensor: Output multivectors. Shape (batch_size, out_features, algebra_dim).
        """
        # We want to compute sum_i(W_ij * x_i).
        # x shape: (B, I, D)
        # W shape: (O, I, D)
        # We can expand dims to compute all products at once.
        # x_exp shape: (B, O, I, D)
        # W_exp shape: (B, O, I, D)
        x_exp = x.unsqueeze(1).expand(-1, self.out_features, -1, -1)
        W_exp = self.weight.unsqueeze(0).expand(x.shape[0], -1, -1, -1)

        # prod shape: (B, O, I, D)
        prod = self.geo_prod(W_exp, x_exp)

        # Sum over the in_features dimension
        # output shape: (B, O, D)
        output = torch.sum(prod, dim=2)

        # Add bias
        output = output + self.bias
        
        return output

class GradeGatedNonLinearity(nn.Module):
    """
    A non-linearity that applies a function (e.g., GELU) only to the scalar
    part of the multivector, preserving the other components (grades).
    """
    def __init__(self, activation=nn.GELU()):
        super().__init__()
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (..., algebra_dim)
        scalar_part = x[..., 0:1]
        non_scalar_part = x[..., 1:]
        
        return torch.cat([self.activation(scalar_part), non_scalar_part], dim=-1)
