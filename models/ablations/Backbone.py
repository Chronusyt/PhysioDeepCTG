"""
Main Model ablation: Backbone.

Keep the original CNN encoder, global average pooling and a classification MLP.
Remove baseline estimation, both deviation pathways, feature fusion, positional
encoding, evidence MIL and all auxiliary losses. Components are defined locally.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Multi-Scale Feature Extraction Components
# =============================================================================

class SqueezeExcitation(nn.Module):
    """Channel attention mechanism for feature recalibration."""
    
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class MultiScaleDilatedConvBlock(nn.Module):
    """
    Multi-Scale Dilated Convolution Block (MSDCB)
    
    Captures temporal features at multiple scales using parallel dilated convolutions.
    """
    
    def __init__(self, in_channels, out_channels, dilations=[1, 2, 4, 8]):
        super().__init__()
        branch_channels = out_channels // len(dilations)
        
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, branch_channels, kernel_size=7, 
                         padding=3*d, dilation=d, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU()
            ) for d in dilations
        ])
        
        self.fusion = nn.Sequential(
            nn.Conv1d(branch_channels * len(dilations), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )
        
        self.se = SqueezeExcitation(out_channels, reduction=4)
        
    def forward(self, x):
        branch_outputs = [branch(x) for branch in self.branches]
        multi_scale = torch.cat(branch_outputs, dim=1)
        fused = self.fusion(multi_scale)
        return self.se(fused)


class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block with growth rate for rich feature extraction.
    """
    
    def __init__(self, channels, growth_rate=32, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.Conv1d(in_ch, growth_rate, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(growth_rate),
                nn.GELU()
            ))
        
        self.lff = nn.Conv1d(channels + num_layers * growth_rate, channels, kernel_size=1)
        
    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(torch.cat(features, dim=1))
            features.append(out)
        return x + self.lff(torch.cat(features, dim=1))


class CNNEncoder(nn.Module):
    """
    CNN Encoder with Multi-Scale Dilated Convolutions and Residual Dense Blocks.
    (Identical to TransCNN_v5)
    """
    
    def __init__(self, input_channels=1, base_channels=32, final_channels=128,
                 dropout=0.1):
        super().__init__()
        
        # Stage 1: input_channels -> base_channels
        self.stage1 = nn.Sequential(
            MultiScaleDilatedConvBlock(input_channels, base_channels, dilations=[1, 2, 4, 8]),
            ResidualDenseBlock(base_channels, growth_rate=16, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        # Stage 2: base_channels -> base_channels * 2
        self.stage2 = nn.Sequential(
            MultiScaleDilatedConvBlock(base_channels, base_channels * 2, dilations=[1, 2, 4]),
            ResidualDenseBlock(base_channels * 2, growth_rate=24, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        # Stage 3: base_channels * 2 -> final_channels
        self.stage3 = nn.Sequential(
            MultiScaleDilatedConvBlock(base_channels * 2, final_channels, dilations=[1, 2]),
            ResidualDenseBlock(final_channels, growth_rate=32, num_layers=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


# =============================================================================
# Global Average Classification
# =============================================================================

class GlobalAverageClassifier(nn.Module):
    """Pool temporal features before applying the Main Model-width classification MLP."""

    def __init__(self, input_dim, num_classes=2, hidden_dim=64):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.classifier(x.mean(dim=1))


class ExplainableCTGClassifier(nn.Module):
    """Pure backbone classification control using the Main Model-width MLP."""

    def __init__(self, input_channels=1, num_classes=2, base_channels=32,
                 final_channels=128, dropout=0.1, classifier_hidden=64):
        super().__init__()
        self.encoder = CNNEncoder(
            input_channels=input_channels,
            base_channels=base_channels,
            final_channels=final_channels,
            dropout=dropout
        )
        self.classifier = GlobalAverageClassifier(
            input_dim=final_channels,
            num_classes=num_classes,
            hidden_dim=classifier_hidden
        )

    def forward(self, x, return_interpretability=False):
        """Pool encoder features before classification; no auxiliary outputs."""
        features = self.encoder(x)
        logits = self.classifier(features.transpose(1, 2))
        if return_interpretability:
            return {'logits': logits}
        return logits

    def predict_proba(self, x):
        """Get probability predictions."""
        return F.softmax(self.forward(x), dim=-1)

    def predict(self, x):
        """Get class predictions."""
        return self.forward(x).argmax(dim=-1)

    def get_interpretation(self, x):
        """Return classification outputs without fabricating temporal evidence."""
        outputs = self.forward(x, return_interpretability=True)
        outputs['prediction'] = outputs['logits'].argmax(dim=-1)
        outputs['probabilities'] = F.softmax(outputs['logits'], dim=-1)
        return outputs


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


