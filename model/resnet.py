import torch
import torch.nn as nn
import torchvision.models as models

class TwoImageResNet(nn.Module):
    
    def __init__(self, output_dim=10, shared_backbone=True):
        super(TwoImageResNet, self).__init__()

        # Load pretrained ResNet backbone
        base_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_dim = base_resnet.fc.in_features
        
        # Remove the classification head
        base_resnet.fc = nn.Identity()

        if shared_backbone:
            self.resnet1 = base_resnet
            self.resnet2 = self.resnet1  # share weights
        else:
            self.resnet1 = base_resnet
            self.resnet2 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.resnet2.fc = nn.Identity()

        # Fusion head
        self.fc = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim)
        )

    def forward(self, img1, img2):
        # Extract features from both images
        feat1 = self.resnet1(img1)  # [B, feature_dim]
        feat2 = self.resnet2(img2)  # [B, feature_dim]
        # Concatenate features
        combined = torch.cat([feat1, feat2], dim=1)
        # Classification/regression head
        out = self.fc(combined)
        return out


# Example usage
if __name__ == "__main__":
    model = TwoImageResNet(output_dim=5, shared_backbone=True)
    img1 = torch.randn(8, 3, 224, 224)  # batch of 8
    img2 = torch.randn(8, 3, 224, 224)
    output = model(img1, img2)
    print(output.shape)  # [8, 5]
