import os  # Add this import
import time
import wandb
import torch
import numpy as np
from PIL import Image
import torch.nn as nn
from tqdm import tqdm
from copy import deepcopy
import torch.optim as optim
from environment import XArm
from collections import deque
from torchvision import transforms
from environment import XARM_Env
from model.model import RMRL_Model
from torch.utils.data import Dataset, DataLoader
from training_data_collector import DataCollector
import glob

x_bins = 10   # x: [-10,10] -> 10 intervals
y_bins = 10   # y: [-10,10] -> 10 intervals
theta_bins = 10  # θ: [-15,15] -> 10 intervals

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PreciseOnlineDataset(Dataset):
    def __init__(self, max_size=100):
        self.data = deque(maxlen=max_size)
        self.device = torch.device("cpu")
    
    def append(self, sample_images, sample_poses, best_x, best_y, best_theta):
        for i in range(sample_images.shape[0]):
            self.data.append((sample_images[i].to(self.device), 
                              sample_poses[i].to(self.device), 
                              best_x.to(self.device), 
                              best_y.to(self.device), 
                              best_theta.to(self.device)))

    def save(self, save_path="./online_dataset.pt"):
        """Save the dataset to a file."""
        torch.save(list(self.data), save_path)
        print(f"Dataset saved to {save_path}")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def load(self, load_path="./online_dataset.pt"):
        """Load dataset from a saved file."""
        try:
            saved_data = torch.load(load_path)
            self.data = deque(saved_data, maxlen=self.data.maxlen)
            print(f"Dataset loaded from {load_path}")
            print(f"Loaded {len(self.data)} samples")
            return True
        except Exception as e:
            print(f"Error loading dataset from {load_path}: {str(e)}")
            return False

    def load_multi_data(self, load_paths):
        """
        Load multiple datasets incrementally from a list of file paths.
        
        Args:
            load_paths (list): List of paths to dataset files
        
        Returns:
            bool: True if any data was loaded successfully
        """
        total_loaded = 0
        combined_data = []
        
        # Sort paths to ensure consistent loading order
        load_paths = sorted(load_paths)
        
        for path in load_paths:
            try:
                # Load new data
                new_data = torch.load(path)
                
                # Extend the combined data list
                combined_data.extend(new_data)
                
                # Update total loaded count
                total_loaded += len(new_data)
                print(f"Loaded {len(new_data)} samples from {path}")
                
            except Exception as e:
                print(f"Error loading {path}: {str(e)}")
                continue
        
        if total_loaded > 0:
            # Update the dataset's deque with all combined data
            self.data = deque(combined_data, maxlen=self.data.maxlen)
            print(f"Total loaded samples from {len(load_paths)} files: {total_loaded}")
            return True
        
        print("No data was loaded from any file")
        return False
    
class RMRL_Trainer:
    def __init__(self, config, policy, env, collector):
        self.config = config
        self.online_dataset = PreciseOnlineDataset()
        self.online_epoch = 4
        self.replay_epoch = 10
        self.online_batch_size = 8
        
        self.name_end = time.strftime("%m%d", time.localtime()) + "02"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize policy network
        self.policy = policy.to(device)
        self.env = env
        if config['optimizer'] == 'Adam':
            self.optimizer = optim.Adam(self.policy.parameters(), lr=config['learning_rate'])
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.95)

        elif config['optimizer'] == 'SGD':
            self.optimizer = optim.SGD(self.policy.parameters(), lr=config['learning_rate'], momentum=0.9)
        self.num_episodes = config['num_episodes']
        # Initialize action spaces
        x_upper, y_upper, theta_upper = 10, 10, 5
        x_lower, y_lower, theta_lower = -10, -10, -5
        self.x_step = (x_upper - x_lower) / config['x_bins']
        self.y_step = (y_upper - y_lower) / config['y_bins']
        self.theta_step = (theta_upper - theta_lower) / config['theta_bins']
        self.x_values = np.linspace(x_lower, x_upper - 1, config['x_bins'])
        self.y_values = np.linspace(y_upper, y_lower - 1, config['y_bins'])
        self.theta_values = np.linspace(theta_lower, theta_upper - 1, config['theta_bins'])
        self.collector = collector
        # Initialize wandb
        self.init_wandb("PreciseVLA")
        self.normal_dist = torch.distributions.Normal(0, 1)
        self.best_loss = float('inf')
        self.best_model_path = None
        self.image_transform = transforms.Compose([
                                transforms.Resize((224, 224)),   # resize to ResNet input
                                transforms.ToTensor(),           # convert to tensor [0,1], CHW
                                transforms.Normalize(            # normalize with ImageNet stats
                                    mean=[0.485, 0.456, 0.406], 
                                    std=[0.229, 0.224, 0.225]
                                )
                            ])
        
        if self.config["continue"]:
            self.load_model()
        if self.config["replay"]:
            self.replay()
        
    def data_collection(self, 
                       instance_num, 
                       epocide_num, 
                       image, 
                       pick_pose, 
                       x, y, predicted_theta, 
                       reward):
        self.collector.data_collector(
            instance_num=instance_num,
            epocide_num=epocide_num,
            image=image,
            pick_pose=pick_pose,
            x=x, y=y, predicted_theta=predicted_theta,
            reward=reward,
                    )
    def init_wandb(self, project_name):
        date_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        self.model_name = date_time+"RL"
        self.date_time = date_time 
        wandb.init(project=project_name, name=self.model_name, config={
            "learning_rate": self.optimizer.param_groups[0]['lr'],
            "num_episodes": self.num_episodes,
            "model_name": self.model_name
        })

    def load_best_model(self):
        """Load the best model checkpoint"""
        if self.best_model_path and os.path.exists(self.best_model_path):
            checkpoint = torch.load(self.best_model_path)
            self.policy.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            return checkpoint['loss']
        return None
    
    def save_model(self, instance_num, episode_num, loss):
        """Save model checkpoint based on loss"""
        if not os.path.exists(self.config['save_dir']):
            os.makedirs(self.config['save_dir'])
        
        # Save regular checkpoint
        checkpoint = {
            'model_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'instance_num': instance_num,
            'episode_num': episode_num,
            'loss': loss,
            'config': self.config
        }
        checkpoint_path = os.path.join(
            self.config['save_dir'],
            f'checkpoint_instance_{instance_num}_episode_{episode_num}_{self.name_end}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        # Save best model if current loss is better
        if loss < self.best_loss:
            self.best_loss = loss
            best_model_path = os.path.join(
                self.config['save_dir'],
                f'best_model{self.name_end}.pt'
            )
            torch.save(checkpoint, best_model_path)
            self.best_model_path = best_model_path
            wandb.log({
                'best_loss': self.best_loss,
                'best_model_path': self.best_model_path
            })
    
    def load_model(self, model_path=None):
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path)
            self.policy.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"Model loaded from {model_path}")
        else:
            print(f"No model found at {model_path}")
    
    def load_data(self, datasets_dir=None):
        """Load the saved training data"""
        dataset = PreciseOnlineDataset(max_size=100)
        dataset_files = glob.glob(datasets_dir + "/*.pt")
        load_success = False
        load_success = dataset.load_multi_data(dataset_files)
        if load_success and len(dataset) > 0:
            # Create dataloader if needed
            dataloader = DataLoader(dataset, 
                                batch_size=self.online_batch_size, 
                                shuffle=True,
                                drop_last=True)
                
            print(f"Successfully loaded {len(dataset)} samples")
            return dataset, dataloader
        else:
            print("Failed to load dataset")
            return None, None
        
    def replay(self, replay_iter=10):
        replay_dataset, replay_dataloader = self.load_data()
        if replay_dataloader:
            print("Pretraining policy model with replay data...")
            for epoch in range(self.replay_epoch):
                for batch in replay_dataloader:
                    batch_images, batch_poses, batch_best_x, batch_best_y, batch_best_theta = batch
                    batch_images = batch_images.to(self.device)
                    batch_poses = batch_poses.to(self.device)
                    batch_best_x = batch_best_x.detach().to(self.device)
                    batch_best_y = batch_best_y.detach().to(self.device)
                    batch_best_theta = batch_best_theta.detach().to(self.device)

                    prob_x, prob_y, prob_theta = self.policy(batch_images, batch_poses)
                    probs = torch.concat([prob_x, prob_y, prob_theta], dim=0)
                    best_sample = torch.concat([batch_best_x, batch_best_y, batch_best_theta], dim=0)
                    loss_fn = torch.nn.CrossEntropyLoss()
                    ce_loss = loss_fn(probs, best_sample.squeeze())
                    self.optimizer.zero_grad()
                    ce_loss.backward()
                    self.optimizer.step()
                    
                    wandb.log({'pretrain_ce_loss': ce_loss.item()})
                print("Pretraining completed.")
        return True
    
    def train(self, num_instances, num_episodes):
        error_flag = False
        for instance_num in tqdm(range(num_instances), desc="Training Instances"):
            print("Training instance:", instance_num)
            self.env.reset()
            best_reward = float('-inf')
            best_prob_x, best_prob_y, best_prob_theta = None, None, None
            input_images = torch.zeros(num_episodes, 3, 224, 224, device=self.device)
            input_poses = torch.zeros(num_episodes, 3, device=self.device)
            rewards_tensor = torch.zeros(num_episodes, device=self.device)
            for episode_num in tqdm(range(num_episodes), desc="Episodes", leave=False):
                instance_image, instance_depth, instanace_pose = self.env.instance_reset()
                input_image = self.image_transform(Image.fromarray(instance_image)).unsqueeze(0).to(self.device)  # [1, 3, 224, 224]
                input_pose = torch.tensor([instanace_pose[0], instanace_pose[1], instanace_pose[-1]],dtype=torch.float32).unsqueeze(0).to(self.device)  # [1,3]
                prob_x, prob_y, prob_theta = self.policy(input_image, 
                                                         input_pose)
                input_images[episode_num, ...] = input_image
                input_poses[episode_num, ...] = input_pose
                # Sample actions
                dist_x = torch.distributions.Categorical(prob_x)
                dist_y = torch.distributions.Categorical(prob_y)
                dist_theta = torch.distributions.Categorical(prob_theta)
                ax = dist_x.sample()
                ay = dist_y.sample()
                at = dist_theta.sample()
                
                log_prob = dist_x.log_prob(ax) + dist_y.log_prob(ay) + dist_theta.log_prob(at)
                adjust = self.normal_dist.sample((3,))
                # Convert to actual values
                x = self.x_values[ax.item()] + adjust[0].item() * self.x_step
                y = self.y_values[ay.item()] + adjust[1].item() * self.y_step
                theta = self.theta_values[at.item()] + adjust[2].item() * self.theta_step
                obs, rewards = self.env.step_acc(x, y, theta)
                pose_reward, image_reward1, image_reward2 = rewards
                R = pose_reward
                rewards_tensor[episode_num] = R
                if obs == None:
                    _, error_flag = self.env.robot.arm.get_bio_gripper_error()
                    if error_flag != 0:
                        R = -10
                        print("Error flag:", error_flag)
                        return False
                    else:
                        obs, R = self.env.step_acc(x, y, theta)
                # Policy gradient
                loss = -log_prob * R
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                loss_value = loss.item()
                # Save model periodically and check if it's the best
                if instance_num % self.config['save_frequency'] == 0 and episode_num == 0:
                    self.save_model(instance_num, episode_num, loss_value)
                # Log metrics
                wandb.log({
                    'loss': loss_value,
                    'reward': R,
                    'pose_reward': pose_reward,
                    'image_reward1': image_reward1,
                    'image_reward2': image_reward2,
                    'instance': instance_num,
                    'episode': episode_num
                })
                # Update best probabilities if reward is the highest
                if R > best_reward:
                    best_reward = R
                    best_prob_x, best_prob_y, best_prob_theta = ax, ay, at
                self.collector.data_collector(instance_num, 
                       episode_num, 
                       instance_image, 
                       instanace_pose, 
                       x, y, theta, 
                       R, prob_x, prob_y, prob_theta)

                
            if self.config["origin"]:
                continue
            if self.config["Normal_replay"]:
                for epoch in range(self.online_epoch):
                    self.optimizer.zero_grad()
                    prob_x, prob_y, prob_theta = self.policy(input_images, 
                                                            input_poses)
                    dist_x = torch.distributions.Categorical(prob_x)
                    dist_y = torch.distributions.Categorical(prob_y)
                    dist_theta = torch.distributions.Categorical(prob_theta)
                    ax = dist_x.sample()
                    ay = dist_y.sample()
                    at = dist_theta.sample()
                    log_prob = dist_x.log_prob(ax) + dist_y.log_prob(ay) + dist_theta.log_prob(at)
                    loss = (-log_prob * rewards_tensor.detach()).mean()
                    loss.backward()
                    # loss_value = loss.item()
                    self.optimizer.step()
                    self.scheduler.step()
                continue
                        
                    # probs = torch.concat([prob_x, prob_y, prob_theta], dim=0)
                    # best_sample = torch.tensor()
            for epoch in range(self.online_epoch):
                self.optimizer.zero_grad()
                # Bx10, Bx10, Bx10
                prob_x, prob_y, prob_theta = self.policy(input_images, 
                                                        input_poses)
                probs = torch.concat([prob_x, prob_y, prob_theta], dim=0)
                best_sample = torch.tensor([best_prob_x.detach(), best_prob_y.detach(), best_prob_theta.detach()], device=self.device).repeat_interleave(prob_x.shape[0])
                loss_fn = torch.nn.CrossEntropyLoss()
                ce_loss = loss_fn(probs, best_sample)
                ce_loss.backward()

                ce_loss_value = ce_loss.item()
                # Log metrics
                wandb.log({
                    'kl_loss': ce_loss_value,
                })
                self.optimizer.step()
                self.scheduler.step()
            self.online_dataset.append(input_images,
                                       input_poses,
                                       best_prob_x,
                                       best_prob_y,
                                       best_prob_theta)
            self.online_dataset.save("./"+"online_dataset_"+self.name_end+".pt")  
            if len(self.online_dataset) >= self.online_batch_size:
                self.online_dataloader = DataLoader(self.online_dataset, 
                                                    batch_size=self.online_batch_size, 
                                                    shuffle=True,
                                                    drop_last=True)
                for epoch in range(self.online_epoch):
                    for batch in self.online_dataloader:
                        batch_images, batch_poses, batch_best_x, batch_best_y, batch_best_theta = batch
                        batch_images = batch_images.to(self.device)
                        batch_poses = batch_poses.to(self.device)
                        batch_best_x = batch_best_x.detach().to(self.device)
                        batch_best_y = batch_best_y.detach().to(self.device)
                        batch_best_theta = batch_best_theta.detach().to(self.device)
                        prob_x, prob_y, prob_theta = self.policy(batch_images, 
                                                                batch_poses)
                        probs = torch.concat([prob_x, prob_y, prob_theta], dim=0)
                        best_sample = torch.tensor([best_prob_x.detach(), best_prob_y.detach(), best_prob_theta.detach()], device=self.device).repeat_interleave(prob_x.shape[0])
                        loss_fn = torch.nn.CrossEntropyLoss()
                        ce_loss = loss_fn(probs, best_sample)
                        ce_loss.backward()
                        self.optimizer.step()
                        self.scheduler.step()
                        wandb.log({'iter_kl_loss': ce_loss.item()})
                # Clear the dataset after one epoch of training
            # Save at the end of each instance
            self.save_model(instance_num, num_episodes-1, loss_value)
        # Save final model
        self.save_model(num_instances-1, num_episodes-1, loss_value)
        # Add this method to the PreciseVLATrainer class
        checkpoint = {
            'model_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'instance_num': instance_num,
            'episode_num': episode_num,
            'loss': loss,
            'config': self.config
        }
        checkpoint_path = os.path.join(
            self.config['save_dir'], 
            f'checkpoint_instance_{instance_num}_episode_{episode_num}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        # Save best model if current loss is better
        if loss < self.best_loss:
            self.best_loss = loss
            best_model_path = os.path.join(
                self.config['save_dir'],
                f'best_model{self.date_time}.pt'
            )
            torch.save(checkpoint, best_model_path)
            self.best_model_path = best_model_path
            wandb.log({
                'best_loss': self.best_loss,
                'best_model_path': self.best_model_path
            })

def main():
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
        'save_dir': 'checkpoints',  # Add this line
        'save_frequency': 5, # Save every 5 instances
        'continue': False,
        'replay': False,
        'optimizer': 'Adam', # Choose between 'Adam' and 'SGD'
        'origin': False,
        'Normal_replay': True,
    }
    robot = XArm(ip="192.168.1.221")
    env = XARM_Env(robot)
    data_collector  = DataCollector()
    output_range = torch.tensor([10, 10, 15])
    policy = RMRL_Model(output_range=output_range,
                             pose_param_dim=config['pose_param_dim'], 
                             hidden_dim=config['hidden_dim'], 
                             output_dim=config['output_dim'],
                             )
    trainer = RMRL_Trainer(config, 
                                policy, 
                                env, 
                                collector = data_collector)
    trainer.train(config['num_instances'],
                  config['num_episodes'] 
                  )
    wandb.finish()

if __name__ == "__main__":
    main()
