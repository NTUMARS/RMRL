import os
import sys
import torch
import numpy as np
from PIL import Image
from copy import deepcopy
# change the root directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchvision import transforms

from environment.robot import XArm
from model.model import PreciseVLAModel
from environment.environment import PreciseVLAEnv

# give me 10 random values the first two between -100 to 100, the last one between -30 to 30
random_pose = [[ -2.49609523,  99.82184424,  14.12475816],
                [ 52.65548091, -22.21510697,  13.44485195],
                [-26.98907292,  29.48979188, -28.02397779],
                [ 43.64076555, -81.36090709,   5.62318394],
                [ 53.84948674,  51.05400118,  27.9859854 ],
                [ 84.22008848,  -6.55855501,   3.82516988],
                [-39.49611229,  32.03466887, -21.55059824],
                [-64.01493005,  18.67403405,  18.81016619],
                [-53.16320377,  -5.13623913, -26.41608219],
                [ 82.53015836,  83.95865401,   6.74061348]]
random_pose_tensor = torch.tensor(random_pose, dtype=torch.int32)

class experiments:
    def __init__(self, env:PreciseVLAEnv, policy:PreciseVLAModel, config:dict):
        assert policy is None or isinstance(policy, PreciseVLAModel), "Policy must be an instance of PreciseVLAModel or None"
        self.env = env
        self.policy = policy
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.instance_num = 0
        self.using_policy = config['usePrecisePolicy'] 
        x_upper, y_upper, theta_upper = 10, 10, 5
        x_lower, y_lower, theta_lower = -10, -10, -5
        self.x_step = (x_upper - x_lower) / config['x_bins']
        self.y_step = (y_upper - y_lower) / config['y_bins']
        self.theta_step = (theta_upper - theta_lower) / config['theta_bins']
        self.x_values = np.linspace(x_lower, x_upper - 1, config['x_bins'])
        self.y_values = np.linspace(y_upper, y_lower - 1, config['y_bins'])
        self.theta_values = np.linspace(theta_lower, theta_upper - 1, config['theta_bins'])
        self.reward_list = []
        self.pose_sample = np.array([0.0, 0.0, -74.0, 180.0, 0.0, 0.0])
        self.Home_Pose = np.array([370, -310, 30, 180, 0, -50])
        self.Ground_plane = -74
        self.normal_dist = torch.distributions.Normal(0, 1)
        self.image_transform = transforms.Compose([
                        transforms.Resize((224, 224)),   # resize to ResNet input
                        transforms.ToTensor(),           # convert to tensor [0,1], CHW
                        transforms.Normalize(            # normalize with ImageNet stats
                            mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225]
                        )
                    ])
        self.init_env()
    
    def init_env(self):
        gripper_status = self.env.robot.gripper.open()
        self.env.robot.move_to_target(self.Home_Pose)
        color_image, depth_image, target_pose = self.env.get_obs()
        self.TARGET_IMG = color_image
        self.TARGET_DEPTH = depth_image
        self.env.TARGET_POSE = target_pose
        self.env.TARGET_POSE[2] = self.Ground_plane
        self.SUB_TARGET_POSE = deepcopy(self.env.TARGET_POSE) + np.array([0, 0, 40, 0, 0, 0])
        
    def trail(self, pose_idx):
        tmp_target_pose = deepcopy(self.pose_sample)
        tmp_target_pose[0] = random_pose_tensor[pose_idx][0].item() + self.env.TARGET_POSE[0]
        tmp_target_pose[1] = random_pose_tensor[pose_idx][1].item() + self.env.TARGET_POSE[1]
        tmp_target_pose[5] = random_pose_tensor[pose_idx][2].item() + self.env.TARGET_POSE[5]
        self.env.INSTANCE_POSE = tmp_target_pose
        self.env.place2target(tmp_target_pose)
        print("Instance:", pose_idx)
        instance_image, instance_img, instanace_pose = self.env.get_obs()
        if self.using_policy:
            input_image = self.image_transform(Image.fromarray(instance_image)).unsqueeze(0).to(self.device)  # [1, 3, 224, 224]
            input_pose = torch.tensor([instanace_pose[0], instanace_pose[1], instanace_pose[-1]],dtype=torch.float32).unsqueeze(0).to(self.device)  # [1,3]
            prob_x, prob_y, prob_theta = self.policy(input_image, 
                                                     input_pose)
            dist_x = torch.distributions.Categorical(prob_x)
            dist_y = torch.distributions.Categorical(prob_y)
            dist_theta = torch.distributions.Categorical(prob_theta)
            ax = dist_x.sample()
            ay = dist_y.sample()
            at = dist_theta.sample()
            adjust = self.normal_dist.sample((3,))
            # Convert to actual values
            x = self.x_values[ax.item()] + adjust[0].item() * self.x_step
            y = self.y_values[ay.item()] + adjust[1].item() * self.y_step
            theta = self.theta_values[at.item()] + adjust[2].item() * self.theta_step
        else:
            x = 0
            y = 0
            theta = 0
        obs, rewards = self.env.step_acc(x, y, theta)
        self.reward_list.append(rewards[0])
    
    def run(self):
        for i in range(random_pose_tensor.shape[0]):
            self.trail(i)
        reward_array = np.array(self.reward_list)
        print("Average Reward:", np.mean(reward_array))
        print("Max Reward:", np.max(reward_array))
        print("Min Reward:", np.min(reward_array))
        print("Std Reward:", np.std(reward_array))
        print("All Rewards:", reward_array)
        # Save the reward array to a file
        save_path = os.path.join(self.config['save_dir'], 'reward_array.npy')
        os.makedirs(self.config['save_dir'], exist_ok=True)
        np.save(save_path, reward_array)
        print(f"Rewards saved to {save_path}")
        
def main(config):
    robot = XArm(ip="192.168.1.221")
    env = PreciseVLAEnv(robot)
    # data_collector  = DataCollector()
    output_range = torch.tensor([10, 10, 15])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config["usePrecisePolicy"]:
        policy = PreciseVLAModel(output_range=output_range,
                                pose_param_dim=config['pose_param_dim'], 
                                hidden_dim=config['hidden_dim'], 
                                output_dim=config['output_dim'],
                                ).to(device)
        policy.load_state_dict(torch.load(config['PolicyPath'])["model_state_dict"])
    else:
        policy = None
    exp = experiments(env, policy, config)
    exp.run()

if __name__ == "__main__":
    print("This is a module file for PreciseVLA experiments. Please run the main training script instead.")
    config = {
        'pose_param_dim': 3,
        'hidden_dim': 256, 
        'output_dim': 10,
        'x_bins': 10,
        'y_bins': 10,
        'theta_bins': 10,
        'learning_rate': 1e-5,
        'num_episodes':16,
        'num_instances':20,
        'data_dir': 'collected_data',
        'save_dir': 'reward',  # Add this line
        'save_frequency': 5,  # Save every 5 instances
        'continue': False,
        'replay': True,
        'optimizer': 'Adam',  # Choose between 'Adam' and 'SGD'
        'usePrecisePolicy': False,
        'PolicyPath': '/home/xyc/Marslab/PreciseVLA/checkpoints_exp/modelRoleRL.pt',
    }
    main(config)  