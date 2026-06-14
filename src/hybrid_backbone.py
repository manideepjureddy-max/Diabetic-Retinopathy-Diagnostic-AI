import torch
import torch.nn as nn
import timm
from timm.models.swin_transformer import SwinTransformerBlock

class HybridSwinBackbone(nn.Module):
    def __init__(self, trans_dim=768):
        super().__init__()
        # EfficientNet-B3 backbone (1536 channels at the final feature map)
        self.cnn = timm.create_model("efficientnet_b3", pretrained=True, features_only=False)
        
        # Swin Transformer Block components
        self.adapter = nn.Conv2d(1536, trans_dim, kernel_size=1)
        self.swin_block = SwinTransformerBlock(dim=trans_dim, input_resolution=(7, 7), num_heads=8)
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        B = x.shape[0]
        # 1. Extract CNN features (Unlocking the full 1536 channels)
        spatial_feat = self.cnn.forward_features(x)

        # 2. Prepare tokens for Swin
        tokens = self.adapter(spatial_feat) # [B, 768, 7, 7]
        tokens = tokens.permute(0, 2, 3, 1) # [B, 7, 7, 768] (Required for timm SwinBlock)

        # 3. Apply Swin Block
        tokens = self.swin_block(tokens)

        # 4. Global Embedding for Classification/XGBoost
        # Transform [B, 7, 7, 768] -> [B, 768]
        global_embed = tokens.permute(0, 3, 1, 2) # [B, 768, 7, 7]
        global_embed = self.global_pool(global_embed).view(B, -1)

        # We return spatial_feat (1536 channels) for the Seg Head and global_embed for Cls Head
        return spatial_feat, global_embed