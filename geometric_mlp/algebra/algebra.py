import torch

def get_algebra(name: str):
    """
    Factory function to get an algebra implementation.
    """
    if name.lower() == 'cl2':
        # Cl(2,0) for 2D geometric algebra
        return {
            "dim": 4,
            "product_mv_mv": geometric_product_cl2,
        }
    # To extend with 3D support, you would add a 'cl3' case for Cl(3,0)
    # which has 8 dimensions.
    # if name.lower() == 'cl3':
    #     return {
    #         "dim": 8,
    #         "product_mv_mv": geometric_product_cl3,
    #     }
    else:
        raise ValueError(f"Algebra '{name}' not supported.")

# Pre-computing the geometric product matrix for Cl(2,0)
# Basis: 1, e1, e2, e12
# A multivector is represented by a 4-element vector [s, v1, v2, b]

# Matrix representation of left-multiplication by basis vectors
# M_e @ x is the geometric product e*x

# M_1 (e=1)
M1 = torch.eye(4)

# M_e1 (e=e1)
Me1 = torch.tensor([
    [0, 1, 0, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, -1, 0]
], dtype=torch.float32)

# M_e2 (e=e2)
Me2 = torch.tensor([
    [0, 0, 1, 0],
    [0, 0, 0, -1],
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], dtype=torch.float32)

# M_e12 (e=e12)
Me12 = torch.tensor([
    [0, 0, 0, 1],
    [0, 0, -1, 0],
    [0, 1, 0, 0],
    [1, 0, 0, 0]
], dtype=torch.float32)

# Stack the matrices for easy indexing
# Shape: (4, 4, 4) where the first dimension is for the basis vector
# of the left operand `a`.
PRODUCT_MATRICES_CL2 = torch.stack([M1, Me1, Me2, Me12], dim=0)

def geometric_product_cl2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Computes the geometric product of two multivectors in Cl(2,0).
    This function is batched.
    
    Args:
        a (torch.Tensor): Left multivector(s). Shape (..., 4).
        b (torch.Tensor): Right multivector(s). Shape (..., 4).
    
    Returns:
        torch.Tensor: The result of a * b. Shape (..., 4).
    """
    # Move matrices to the same device as input tensors
    product_matrices = PRODUCT_MATRICES_CL2.to(a.device)
    # Transform `a` into its matrix representation for left-multiplication.
    # `a` has shape (..., 4), we use einsum to scale the basis matrices.
    # M_a has shape (..., 4, 4)
    M_a = torch.einsum('...i,ijk->...jk', a, product_matrices)
    
    # Apply M_a to b. We need to add a dimension to b for matrix multiplication.
    # b_exp has shape (..., 4, 1)
    b_exp = b.unsqueeze(-1)
    
    # result has shape (..., 4, 1)
    result = M_a @ b_exp
    
    # Squeeze the last dimension to get back to a multivector shape (..., 4)
    return result.squeeze(-1)

