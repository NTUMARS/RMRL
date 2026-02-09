import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class RMRL_Model(nn.Module):
    def __init__(self, output_range, pose_param_dim=3, hidden_dim=256, output_dim=10):
        super(RMRL_Model, self).__init__()

        # --- Image Encoder (ResNet18 backbone) ---
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # --- Image Encoder (ResNet50 backbone) ---
        # resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # remove the classification head (fc)
        self.img_encoder = nn.Sequential(*list(resnet.children())[:-1])  # output: [B, 512, 1, 1]
        img_feature_dim = 512
        self.output_range = output_range

        # --- Pose param encoder ---
        self.pose_fc = nn.Sequential(
            nn.Linear(pose_param_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # --- Fusion + output ---
        fusion_dim = img_feature_dim + hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),  # output robot pose (7D)
            nn.ReLU()  # ensure output range is [-1, 1]
        )
        self.x_head = nn.Sequential(nn.Linear(hidden_dim, output_dim),
                                    nn.Softmax())
        self.y_head = nn.Sequential(nn.Linear(hidden_dim, output_dim),
                                    nn.Softmax())
        self.theta_head = nn.Sequential(nn.Linear(hidden_dim, output_dim),
                                         nn.Softmax())
    def forward(self, image, pose_params):
        # image -> ResNet features
        img_feat = self.img_encoder(image)        # [B, 512, 1, 1]
        img_feat = img_feat.view(img_feat.size(0), -1)  # flatten -> [B, 512]
        # other inputs
        pose_emb = self.pose_fc(pose_params)      # [B, hidden_dim]
        # concat all
        x = torch.cat([img_feat, pose_emb], dim=-1)
        # predict final pose
        x = self.fusion(x)   
        px = self.x_head(x)
        py = self.y_head(x)
        ptheat = self.theta_head(x)# [B, 7]
        return px, py, ptheat
    
if __name__ == '__main__':
    output_range = torch.tensor([10, 10, 15])
    model = RMRL_Model(output_range=output_range)
    image = torch.randn(1, 3, 224, 224)   # batch of 4 images
    pose_params = torch.randn(1, 3)       # 7 input pose parameters
    px, py, ptheta = model(image, pose_params)
    print(px, py, ptheta) 