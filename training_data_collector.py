import os
import torch
import pickle

class DataCollector:
    def __init__(self, save_dir="collected_data"):
        self.data = {}  # {epocide_num: {instance_num: {...}}}
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def data_collector(self, 
                       instance_num:int, 
                       epocide_num:int, 
                       image, 
                       pick_pose:torch.Tensor, 
                       x, y, predicted_theta,
                       reward:float,
                       p_x, p_y, p_theta):
        """
        Collect and save training data from each iteration.

        Args:
            instance_num: The index of the training instance in the episode.
            epocide_num: The current episode number.
            image: Torch tensor of the observed image.
            pick_pose: Torch tensor representing the pick pose.
            pick_theta: Orientation angle (float).
            reward: Obtained reward (float).
        """
        # Initialize episode container if not exist
        if epocide_num not in self.data:
            self.data[epocide_num] = {}

        # Save instance data
        self.data[epocide_num][instance_num] = {
            "image": image,  # store on CPU to save GPU memory
            "pick_pose": pick_pose,
            "reward": float(reward),
            "x": float(x),
            "y": float(y),
            "predicted_theta": float(predicted_theta),
            "p_x": p_x,
            "p_y": p_y,
            "p_theta": p_theta
        }
        instance_dir = os.path.join(self.save_dir, f"instance_{instance_num}")
        os.makedirs(instance_dir, exist_ok=True)
        # Optional: Save after each instance to disk
        save_path = os.path.join(instance_dir,f"episode_{epocide_num}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(self.data[epocide_num], f)

        print(f"Saved instance {instance_num} of episode {epocide_num} to {save_path}")
        
        
import pickle

def load_episode(file_path: str):
    """
    Load the saved data of one episode from pickle file.
    
    Args:
        file_path: Path to the pickle file (e.g., 'collected_data/episode_1.pkl')
    
    Returns:
        dict: {instance_num: {"image": tensor, "pick_pose": tensor, "pick_theta": float, "reward": float}}
    """
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data


if __name__ == "__main__":
    collector = DataCollector()

    # Example inputs
    img = torch.randn(1, 3, 64, 64)        # fake image
    pose = torch.tensor([0.5, 0.2, 0.8])   # example pose
    theta = 1.57                           # radians
    reward = 10.0

    collector.data_collector(
        instance_num=1,
        epocide_num=1,
        image=img,
        pick_pose=pose,
        pick_theta=theta,
        reward=reward
    )
    # data = load_episode("/home/xyc/Marslab/PreciseVLA/collected_data/instance_1/episode_1.pkl")
    # print(data)
