import torch
import torch.nn as nn
from .layers import GeometricLinear, GradeGatedNonLinearity
from .algebra.algebra import get_algebra

class GeometricMLP(nn.Module):
    """
    A full model implementing a Geometric MLP for image classification.
    """
    def __init__(self, config: dict, num_classes: int = 10):
        super().__init__()
        self.config = config
        model_cfg = config['model']
        
        self.algebra_name = model_cfg['algebra']
        algebra_info = get_algebra(self.algebra_name)
        self.algebra_dim = algebra_info["dim"]
        
        self.patch_size = model_cfg['patch_size']
        self.hidden_dim = model_cfg['hidden_dim']
        self.num_layers = model_cfg['num_layers']
        
        # For MNIST 28x28 images.
        image_size = 28
        num_patches = (image_size // self.patch_size) ** 2
        
        # This layer embeds a patch into a multivector.
        # A 2x2 patch has 4 pixels. In Cl(2,0), a multivector has 4 components.
        # This provides a direct mapping from patch pixels to multivector components.
        # For color images (C=3), you would change patch_dim to self.patch_size**2 * 3
        patch_dim = self.patch_size ** 2
        if patch_dim != self.algebra_dim:
            # If patch pixels don't match algebra dim, use a linear layer for embedding.
            self.patch_embedder = nn.Linear(patch_dim, self.algebra_dim)
        else:
            # Otherwise, use an identity mapping (no embedding layer needed).
            self.patch_embedder = nn.Identity()

        # Learnable positional embeddings for each patch
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, self.algebra_dim) * 0.02)

        # The stack of Geometric MLP layers
        mlp_layers = []
        in_dim = num_patches
        for i in range(self.num_layers):
            out_dim = self.hidden_dim if i < self.num_layers - 1 else num_classes
            mlp_layers.append(GeometricLinear(in_dim, out_dim, self.algebra_name))
            if i < self.num_layers - 1:
                mlp_layers.append(GradeGatedNonLinearity())
                in_dim = self.hidden_dim
        
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W), e.g., (B, 1, 28, 28)
        
        # 1. Unfold image into patches
        # Output shape: (B, C * P * P, Num_Patches), e.g. (B, 4, 196)
        patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], -1, self.patch_size**2)
        # patches shape: (B, Num_Patches, Patch_Dim)

        # 2. Embed patches into multivectors
        # mv_patches shape: (B, Num_Patches, Algebra_Dim)
        mv_patches = self.patch_embedder(patches)

        # 3. Add positional embedding
        mv_patches = mv_patches + self.pos_embedding

        # 4. Pass through Geometric MLP
        # output_mv shape: (B, Num_Classes, Algebra_Dim)
        output_mv = self.mlp(mv_patches)

        # 5. Compute logits for classification
        # The loss function should be robust and consider all blades.
        # We use the squared magnitude of the output multivectors as logits.
        # This is rotationally invariant if the input is properly transformed.
        # For Cl(p,q), magnitude squared is <A * A.conj()>.
        # For Cl(2,0), conj(s+v1+v2+b) = s-v1-v2-b.
        # A simpler proxy that works well is the sum of squares of components.
        logits = torch.sum(output_mv**2, dim=-1)
        
        return logits
