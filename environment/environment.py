import cv2
import math
import os
import time
import torch
import yaml
import numpy as np
import pypose as pp
from PIL import Image
from .robot import XArm
import supervision as sv
from copy import deepcopy
from .camera import RealSenseCamera
from typing import Any, Dict, List
from .sam2.build_sam import build_sam2
from torchvision.ops import box_convert
import groundingdino.datasets.transforms as T
from .sam2.sam2_image_predictor import SAM2ImagePredictor
from groundingdino.util.inference import load_model, predict
from skimage.metrics import structural_similarity as ssim

def angle_similarity(angle1, angle2):
    # 角度转弧度
    a1, a2 = np.deg2rad(angle1), np.deg2rad(angle2)
    return np.cos(a1 - a2)

def mse(img1, img2):
    """Mean Squared Error"""
    return np.mean((img1 - img2) ** 2)

def central_area_depth(depth_image: np.ndarray, masks_array: np.ndarray, ratio: float = 0.3) -> float:
    """
    Get the average depth of the central area of a masked region.

    Parameters:
        depth_image (np.ndarray): Depth image.
        masks_array (np.ndarray): Binary mask (same size as depth_image).
        ratio (float): Fraction of the bounding box (0<ratio<=1) to take as the central area.

    Returns:
        float: Average depth of the central area (0 if no valid depth).
    """
    # Find mask coordinates
    ys, xs = np.where(masks_array > 0)
    if len(xs) == 0 or len(ys) == 0:
        return 0.0

    # Bounding box of the mask
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Compute central region
    w = x_max - x_min
    h = y_max - y_min
    x_mid = (x_min + x_max) // 2
    y_mid = (y_min + y_max) // 2
    half_w = int(w * ratio / 2)
    half_h = int(h * ratio / 2)

    x1, x2 = max(x_mid - half_w, 0), min(x_mid + half_w, depth_image.shape[1])
    y1, y2 = max(y_mid - half_h, 0), min(y_mid + half_h, depth_image.shape[0])

    # Extract central masked region
    central_mask = np.zeros_like(masks_array)
    central_mask[y1:y2, x1:x2] = 1
    central_mask = central_mask * masks_array  # ensure it's inside original mask

    # Depth values inside central area
    central_depths = depth_image[central_mask > 0]

    if central_depths.size > 0:
        return float(np.mean(central_depths))  # or np.median(central_depths)
    else:
        return 0.0
def red_to_white(image: np.ndarray) -> np.ndarray:
    """
    Convert red pixels in an image to white.

    Parameters:
        image (np.ndarray): Input BGR image.

    Returns:
        np.ndarray: Output image with red pixels turned white.
    """
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define red color ranges in HSV
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    # Create masks for red regions
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Copy image to avoid modifying original
    output = image.copy()
    output[mask > 0] = [255, 255, 255]  # white
    # output[mask > 0] = [0, 255, 0]  # green in BGR
    # output[mask > 0] = [255, 0, 0]  # blue in BGR
    # gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # output = image.copy()
    # output[mask > 0] = gray_bgr[mask > 0]
    return output

def annotate(image_source: np.ndarray, boxes: torch.Tensor, logits: torch.Tensor, phrases: List[str], masks=None) -> np.ndarray:
    
    """    
    This function annotates an image with bounding boxes and labels.

    Parameters:
    image_source (np.ndarray): The source image to be annotated.
    boxes (torch.Tensor): A tensor containing bounding box coordinates.
    logits (torch.Tensor): A tensor containing confidence scores for each bounding box.
    phrases (List[str]): A list of labels for each bounding box.

    Returns:
    np.ndarray: The annotated image.
    """

    if type(masks)!=np.ndarray:
        detections = sv.Detections(xyxy=boxes,
                                   class_id=np.array(list(range(len(phrases)))))
        print("No Mask")
    else:
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        detections = sv.Detections(
            xyxy=boxes,  # (n, 4)
            mask=masks.astype(bool),  # (n, h, w)
            class_id= np.array(list(range(len(phrases))))
            )

    labels = [
        f"{phrase} {logit:.2f}"
        for phrase, logit
        in zip(phrases, logits)
    ]

    bbox_annotator = sv.BoxAnnotator()
    annotated_frame = cv2.cvtColor(image_source.copy(), cv2.COLOR_RGB2BGR)
    label_annotator = sv.LabelAnnotator()
    annotated_frame = bbox_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
    if type(masks)!=np.ndarray:
        return annotated_frame
    else:
        # print("adding mask")
        mask_annotator = sv.MaskAnnotator()
        annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
        return annotated_frame  

class XARM_Env():
    TARGET_POSE = None
    SUB_TARGET_POSE = None
    TARGET_IMG = None
    INSTANCE_POSE = None
    SUB_INSTANCE_POSE = None
    
    def __init__(self, robot: XArm, config_path: str = "config/environment.yaml"):
        cfg = self._load_config(config_path)
        self.SAM2_CHECKPOINT = self._resolve_path(cfg["sam2_checkpoint"])
        self.SAM2_MODEL_CONFIG = self._resolve_path(cfg["sam2_model_config"])
        self.GROUNDING_DINO_CONFIG = self._resolve_path(cfg["grounding_dino_config"])
        self.GROUNDING_DINO_CHECKPOINT = self._resolve_path(cfg["grounding_dino_checkpoint"])
        self.DEVICE = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ROBOT_IP = cfg["robot_ip"]
        self.camera2_pose = pp.LieTensor(cfg["camera2_pose"], ltype=pp.SE3_type)
        self.TEXT_PROMPT = cfg["text_prompt"]
        self.BOX_TRESHOLD = float(cfg["box_threshold"])
        self.TEXT_TRESHOLD = float(cfg["text_threshold"])
        self.K = np.array(cfg["camera_intrinsics"], dtype=np.float32)
        self.Ground_plane = float(cfg["ground_plane"])
        self.Ground_Height = self.Ground_plane / 1000.0
        self.Home_Pose = np.array(cfg["home_pose"], dtype=np.float32)
        self.camera_config_path = self._resolve_path(cfg["camera_config_path"])
        
        # Observation: RGB camera image (64x64x3)
        # Internal state
        self.ee_pose = np.zeros(6)  # current EE pose
        self.goal_pose = np.array([0.3, 0.2, 0.5, 0, 0, 0])  # example goal
        self.cameras = RealSenseCamera(config_file=self.camera_config_path)
        self.init_models()
        self.robot = robot
        self.init_robot()
        self.image_num = 0

    def _resolve_path(self, path: str) -> str:
        return os.path.abspath(os.path.expandvars(os.path.expanduser(path)))

    def _load_config(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Environment config not found: {path}. "
                "Create it based on config/environment.yaml."
            )
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg
        
    def init_robot(self):
        gripper_status = self.robot.gripper.open()
        self.robot.move_to_target(self.Home_Pose)
        color_image, depth_image, target_pose = self.get_obs()
        self.TARGET_IMG = color_image
        self.TARGET_DEPTH = depth_image
        self.TARGET_POSE = target_pose
        self.TARGET_POSE[2] = self.Ground_plane
        self.SUB_TARGET_POSE = deepcopy(self.TARGET_POSE) + np.array([0, 0, 40, 0, 0, 0])
        # self.cal_image_reward(self.TARGET_IMG, self.TARGET_IMG)
        print("Finishing initializing robot")
        
    def get_pose(self, pixel_uv, depth, K, camera_pose):
        """
        pixel_uv: (u, v) pixel coordinates of the apple
        depth: depth at (u,v), in meters
        K: 3x3 intrinsic matrix
        camera_pose: 4x4 transformation matrix (camera to world)
        """
        u, v = pixel_uv
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Convert (u,v,depth) to 3D camera coordinates
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        point_camera = np.array([x, y, z, 1.0])  # homogeneous coords
        # Transform to world coordinates
        point_world = camera_pose @ point_camera
        return point_world[:3]  # Return X_w, Y_w, Z_w
    
    def load_models(self, gd_config: str, 
                gd_checkpoint: str, 
                sam_config: str, 
                sam_checkpoint: str, 
                device: str = "cpu") -> Any:
        grounding_model = load_model(
            model_config_path=gd_config, 
            model_checkpoint_path=gd_checkpoint,
            device=device
            )
        sam2_model = build_sam2(sam_config, sam_checkpoint, device=device)
        sam2_predictor = SAM2ImagePredictor(sam2_model)
        return grounding_model, sam2_predictor
    
    def init_models(self): 
        self.grounding_model, self.sam2_predictor = self.load_models(
            gd_config=self.GROUNDING_DINO_CONFIG,
            gd_checkpoint=self.GROUNDING_DINO_CHECKPOINT,
            sam_config=self.SAM2_MODEL_CONFIG,
            sam_checkpoint=self.SAM2_CHECKPOINT,
            device=self.DEVICE)  

    def reset(self):
        print("Environment reset")
        # Open the gripper
        # Localize the object
        # Update the target pose
        # Move to the target pose
        # Close the gripper
        # Lift the plate
        # Random the pose
        # Move to the random pose
        # Release the plate
        # Go back to home
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            self.robot.arm.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()
        # cur_target_img, _, cur_target_pose = self.get_obs()
        # self.TARGET_POSE = cur_target_pose.copy()
        
        # self.TARGET_IMG = deepcopy(cur_target_img)
        # save the target image
        cv2.imwrite(f"./target_image/target_image_{self.image_num}.png", self.TARGET_IMG[...,::-1])
        self.image_num += 1
        # sub_target_pose = deepcopy(self.TARGET_POSE)
        # sub_target_pose[2] = sub_target_pose[2]+40
        # self.SUB_TARGET_POSE = sub_target_pose
        # self.robot.move_to_target(self.SUB_TARGET_POSE)
        # self.robot.move_to_target(self.TARGET_POSE)
        # gripper_status =self.robot.gripper.close()
        x = np.random.uniform(-100, 100)
        y = np.random.uniform(-100, 100)
        rot_z = np.random.uniform(-30, 30)
        random_pose = np.array([self.TARGET_POSE[0]+x, 
                                self.TARGET_POSE[1]+y, 
                                self.TARGET_POSE[2], 
                                self.TARGET_POSE[3], 
                                self.TARGET_POSE[4], 
                                self.TARGET_POSE[5]+rot_z])
        sub_random_pose = np.array([self.TARGET_POSE[0]+x, 
                                    self.TARGET_POSE[1]+y, 
                                    self.TARGET_POSE[2]+40, 
                                    self.TARGET_POSE[3], 
                                    self.TARGET_POSE[4], 
                                    self.TARGET_POSE[5]+rot_z])  
        # self.robot.move_to_target(sub_random_pose)    
        # self.robot.move_to_target(random_pose)
        # gripper_status = self.robot.gripper.open() 

        self.robot.move_to_target(self.Home_Pose)
        self.SUB_INSTANCE_POSE = deepcopy(sub_random_pose)
        self.INSTANCE_POSE = deepcopy(random_pose)
        # # TODO
        obs = None
        return obs, 1
    
    def cal_distance(self, pose1, pose2):
        x1 = pose1[0]/100
        y1 = pose1[1]/100
        x2 = pose2[0]/100
        y2 = pose2[1]/100
        theta1 = pose1[5]
        theta2 = pose2[5]
        pos_dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
        rot_dist = np.abs(theta1-theta2)
        return pos_dist, rot_dist
    
    def instance_reset(self):
        # Target_pose to Instance_pose
        print("Instance reset")
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            self.robot.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()
        color_image, depth_image, target_pose = self.get_obs()
        dif_pos, dif_rot = self.cal_distance(self.TARGET_POSE, target_pose)
        print(f"Pose difference: {dif_pos:.1f} m, {dif_rot:.1f} deg")
        if dif_pos>2 or dif_rot>10:
            target_pose = deepcopy(self.TARGET_POSE)
        target_pose[2] = target_pose[2]+40
        self.robot.move_to_target(target_pose)
        self.robot.increase_z(-40)
        gripper_status =self.robot.gripper.close()
        if gripper_status==False:
            self.robot.increase_z(40)
            self.robot.arm.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()
            self.robot.increase_z(-40)
            gripper_status =self.robot.gripper.close()
        time.sleep(1)
        self.robot.increase_z(40)
        self.robot.move_to_target(self.SUB_INSTANCE_POSE)
        self.robot.move_to_target(self.INSTANCE_POSE)
        gripper_status = self.robot.gripper.open()
        self.robot.increase_z(40)
        if gripper_status==False:
            self.robot.arm.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()        
        self.robot.move_to_target(self.Home_Pose)
        color_image, depth_image, instance_target_pose = self.get_obs()
        print(f"Instance target pose in Instance reset: {instance_target_pose}")
        return color_image, depth_image, instance_target_pose
    
    def get_orientation_pca(self, mask):
        # Find all non-zero (foreground) pixels
        ys, xs = np.nonzero(mask.squeeze())
        coords = np.column_stack((xs, ys))
        # PCA
        mean = np.mean(coords, axis=0)
        cov = np.cov(coords.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # The principal component (largest eigenvalue)
        principal_axis = eigenvectors[:, np.argmax(eigenvalues)]

        # Angle in radians
        angle_rad = np.arctan2(principal_axis[1], principal_axis[0])
        angle_deg = np.degrees(angle_rad)
        return angle_deg, mean

    def get_obs(self, visualization=False):
        # Create window and trackbar fo
        print("Starting to get observation")
        count_num = 0
        target_pose_list = []
        while True:
            camera_obs = self.cameras.get_observation()
            color_image_ori = camera_obs["global_color_obs"]
            depth_image_ori = camera_obs["global_depth_obs"]
            # color_image = red_to_white(color_image_ori.copy())
            color_image = color_image_ori.copy()
            image_source = np.asarray(color_image)
            transform = T.Compose(
                [
                    T.RandomResize([800], max_size=1333),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            image_transformed, _  = transform(Image.fromarray(color_image), None)
            boxes, logits, phrases = predict(
                    model=self.grounding_model, 
                    image=image_transformed, 
                    caption=self.TEXT_PROMPT, 
                    box_threshold=self.BOX_TRESHOLD, 
                    text_threshold=self.TEXT_TRESHOLD)
            self.sam2_predictor.set_image(image_source)
            h, w, _ = image_source.shape
            in_boxes = boxes * torch.Tensor([w, h, w, h])
            input_boxes = box_convert(boxes=in_boxes, 
                                        in_fmt="cxcywh", 
                                        out_fmt="xyxy").numpy()
            if len(input_boxes) == 0:
                print("No boxes detected.")
                continue
            target_box = input_boxes[0].copy()
            mid_point = (target_box[:2] + target_box[2:]) / 2
            masks, scores, _ = self.sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False)
            masks_array = np.array(masks[0])
            angle_deg, center = self.get_orientation_pca(masks_array)
            # Compute direction vector from angle
            if angle_deg > 90:
                angle_deg -= 180
            elif angle_deg < -90:
                angle_deg += 180

            # average_depth = central_area_depth(depth_image, masks_array)
            masked_depth = depth_image_ori * masks_array
            average_depth = np.mean(masked_depth[masked_depth > 0])
            target_pose = self.get_pose(mid_point, 
                                    average_depth/1000, # Convert mm to m
                                    self.cameras.global_K, 
                                    self.camera2_pose.matrix().numpy())
            target_pose_arr = np.array(target_pose).copy()
            target_pose_arr[2] = self.Ground_Height
            target_pose_arr = target_pose_arr*1000  # Convert to mm
            target_pose_arr = np.concatenate((target_pose_arr, [180, 0, -angle_deg+30]))  # Add homogeneous coordinate
            if visualization:
                print(f"Target pose: {target_pose}")
                print(f"Average depth for the object: {average_depth:.2f} mm")
                annotated_frame = annotate(image_source=image_source.copy(), boxes=input_boxes, logits=logits, phrases=phrases, masks=masks)
                annotated_frame = annotated_frame[...,::-1] # BGR to RGB
                cv2.imshow("grounding dino", annotated_frame) 
                key = cv2.waitKey(1)
                annotate_image = Image.fromarray(annotated_frame)
                continue
            # 
            # if key&0xFF ==ord('q') or key==27:
            #     cv2.destroyAllWindows()
            #     return color_image, depth_image, target_pose_arr
            target_pose_list.append(target_pose_arr)
            count_num += 1
            if count_num >= 5:
                count_num = 0
                target_poses_array = np.array(target_pose_list)                
                average_target_pose = np.mean(target_poses_array, axis=0)
                return color_image_ori.copy(), depth_image_ori.copy(), average_target_pose.copy()           
    
    def get_actions(self):
        pass
    
    def cal_pose_reward(self, pred_pose, goal_pose, w_pos=1.0, w_rot=0.5):
        """
        Reward function for pose matching.

        Args:
            pred_pose: np.array of shape (7,), predicted pose [x, y, z, qx, qy, qz, qw]
            goal_pose: np.array of shape (7,), target pose [x, y, z, qx, qy, qz, qw]
            w_pos: weight for position error
            w_rot: weight for rotation error

        Returns:
            reward: scalar reward value
        """

        # --- Position distance (Euclidean) ---
        pos_pred = pred_pose[:2]/100  # Convert mm to m
        pos_goal = goal_pose[:2]/100
        pos_error = np.linalg.norm(pos_pred - pos_goal)

        # Rotation error : degrees between two quaternions
        # quat: (qx, qy, qz)
        quat_pred = pred_pose[-1]
        quat_goal = goal_pose[-1]

        # quaternion similarity: cos(theta/2) = |dot(q1, q2)|
        rot_error = 1 - angle_similarity(quat_pred, quat_goal)

        # --- Reward shaping ---
        # Higher reward when errors are smaller
        reward = np.exp(-w_pos * pos_error - w_rot * rot_error)
        # print("Pose reward:", reward)
        return reward
    
    def cal_image_reward(self, img_pred, img_goal):
        """
        img_pred, img_goal: torch.Tensor of shape (1, H, W), grayscale normalized [0,1]
        """
        img_pred_crop = img_pred[120:360, 160:480]
        img_goal_crop = img_goal[120:360, 160:480]
        
        img_pred_gray = cv2.cvtColor(img_pred_crop, cv2.COLOR_BGR2GRAY)
        img_goal_gray = cv2.cvtColor(img_goal_crop, cv2.COLOR_BGR2GRAY)
        reward, _ = ssim(img_pred_gray, img_goal_gray, full=True)
        # print("Image reward:", reward)
        return reward, math.exp(-0.01*mse(img_pred_crop, img_goal_crop))
        
    def cal_reward(self, obs):
        pose_reward = self.cal_pose_reward(obs["final_target_pose"],
                                         self.TARGET_POSE)
        image_reward1, image_reward2 = self.cal_image_reward(obs["final_color_image"],
                                             self.TARGET_IMG)
        return pose_reward, image_reward1, image_reward2
        
    def step(self, target_pose):
        # Send action to robot
        # self.robot.set_joint_velocities(action)
        # Get observation (camera image)
        print("Step function called")
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        # first_color_image, first_depth_image, target_pose = self.get_obs()
        target_pose[2] = target_pose[2]+40
        self.robot.move_to_target(target_pose)
        self.robot.increase_z(-40)
        gripper_status =self.robot.gripper.close()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        # time.sleep(1)
        self.robot.increase_z(40)
        self.robot.move_to_target(self.SUB_TARGET_POSE)
        self.robot.move_to_target(self.TARGET_POSE)
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        self.robot.increase_z(40)
        self.robot.move_to_target(self.Home_Pose)
        time.sleep(2)
        final_color_image, final_depth_image, final_target_pose = self.get_obs()
        obs = {
            "final_color_image": final_color_image,
            "final_depth_image": final_depth_image,
            "final_target_pose": final_target_pose,
        }
        reward = self.cal_reward(obs)
        return obs, reward
    def step_acc(self, delta_x, delta_y, delta_theta):
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        first_color_image, first_depth_image, target_pose = self.get_obs()
        target_pose[0] = target_pose[0]+delta_x
        target_pose[1] = target_pose[1]+delta_y
        target_pose[-1] = target_pose[-1]+delta_theta
        target_pose[2] = target_pose[2]+40
        self.robot.move_to_target(target_pose)
        self.robot.increase_z(-40)
        gripper_status =self.robot.gripper.close()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        time.sleep(1)
        self.robot.increase_z(40)
        self.robot.move_to_target(self.SUB_TARGET_POSE)
        self.robot.move_to_target(self.TARGET_POSE)
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            return None, -1
        time.sleep(1)
        self.robot.increase_z(40)
        self.robot.move_to_target(self.Home_Pose)
        final_color_image, final_depth_image, final_target_pose = self.get_obs()
        print("final_target_pose", final_target_pose)
        print("TARGET_POSE", self.TARGET_POSE)
        obs = {
            "final_color_image": final_color_image,
            "final_depth_image": final_depth_image,
            "final_target_pose": final_target_pose,
        }
        reward = self.cal_reward(obs)
        distance, rot_distance = self.cal_distance(final_target_pose, self.TARGET_POSE)
        print(f"Distance to target: {distance:.2f} cm, {rot_distance:.2f} deg")
        if distance>2 or rot_distance>10:
            sub_final_target_pose = deepcopy(final_target_pose) + np.array([0, 0, 40, 0, 0, 0])
            self.robot.move_to_target(sub_final_target_pose)
            self.robot.move_to_target(final_target_pose)
            gripper_status = self.robot.gripper.close()
            self.robot.increase_z(40)
            self.robot.move_to_target(self.SUB_TARGET_POSE)
            self.robot.move_to_target(self.TARGET_POSE)
            gripper_status = self.robot.gripper.open()
            self.robot.increase_z(40)
            self.robot.move_to_target(self.Home_Pose)
            print("Re-adjusted the position")
        return obs, reward
    
    def step_test(self, target_pose):
        # Send action to robot
        # self.robot.set_joint_velocities(action)
        # Get observation (camera image)
        gripper_status = self.robot.gripper.open()
        first_color_image, first_depth_image, target_pose = self.get_obs()
        first_target_pose = target_pose.copy()
        target_pose[2] = target_pose[2]+40
        self.robot.move_to_target(target_pose)
        self.robot.increase_z(-40)
        gripper_status =self.robot.gripper.close()
        time.sleep(1)
        self.robot.increase_z(40)
        self.robot.move_to_target(self.SUB_TARGET_POSE)
        self.robot.move_to_target(self.TARGET_POSE)
        gripper_status = self.robot.gripper.open()
        self.robot.increase_z(40)
        self.robot.move_to_target(self.Home_Pose)
        final_color_image, final_depth_image, final_target_pose = self.get_obs()
        obs = {
            "first_color_image": first_color_image,
            "first_depth_image": first_depth_image,
            "final_color_image": final_color_image,
            "final_depth_image": final_depth_image,
            "first_target_pose": first_target_pose,
            "final_target_pose": final_target_pose,
        }
        reward = self.cal_reward(obs)
        return obs, reward
    
    def place2target(self, target_pose):
        gripper_status = self.robot.gripper.open()
        if gripper_status==False:
            self.robot.increase_z(40)
            self.robot.arm.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()
        _, _, pose = self.get_obs()
        self.robot.move_to_target(pose + np.array([0, 0, 40, 0, 0, 0]))
        self.robot.move_to_target(pose)
        gripper_status =self.robot.gripper.close()
        if gripper_status==False:
            self.robot.increase_z(40)
            self.robot.arm.clean_bio_gripper_error()
            gripper_status = self.robot.gripper.open()
            self.robot.increase_z(-40)
            gripper_status =self.robot.gripper.close()
        time.sleep(1)
        self.robot.increase_z(40)     
        self.robot.move_to_target(target_pose + np.array([0, 0, 40, 0, 0, 0]))
        self.robot.move_to_target(target_pose)
        gripper_status = self.robot.gripper.open()
        self.robot.increase_z(40)
        self.robot.move_to_target(self.Home_Pose)
        print("Placing to target done")
        

if __name__ == "__main__":

    robot = XArm(ip="192.168.1.221")
    env = XARM_Env(robot)
    obs, reward = env.step()
    print("Final Reward is", reward)
    
    
