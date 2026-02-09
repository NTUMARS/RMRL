import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionDecoder(nn.Module):
    
    def __init__(self, latent_dim, action_dim, hidden_dim=256, action_low=-1.0, action_high=1.0):
        super(ActionDecoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, action_dim)

        # bounds for squashing
        self.register_buffer("action_low", torch.tensor(action_low).expand(action_dim))
        self.register_buffer("action_high", torch.tensor(action_high).expand(action_dim))

    def forward(self, 
                image_features, 
                current_pose, 
                ):
        """
        z: [batch, latent_dim]
        returns: [batch, action_dim] in [action_low, action_high]
        """
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        raw_action = self.fc_out(h)

        # squash with tanh to respect bounds
        action = (self.action_high + self.action_low)/2 + \
                 (self.action_high - self.action_low)/2 * torch.tanh(raw_action)
        return action
    