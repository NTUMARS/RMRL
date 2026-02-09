import cv2
import yaml
import numpy as np
import pyrealsense2 as rs
import sys

class RealSenseCamera:
    def __init__(self, config_file, width=640, height=480, fps=30, obs_size=64):
        # Configure depth and color streams
        self.width = width
        self.height = height
        config = yaml.load(open(config_file), Loader=yaml.FullLoader)
        print(config)
            
        wrist_camera_serial = config['wrist_camera_serial']
        global_camera_serial = config['global_camera_serial']

        serial_wrist = wrist_camera_serial # wrist cameraerjsss
        serial_global = global_camera_serial

        # self.pipeline_wrist, self.config_wrist = self.create_pipeline(serial_wrist, 
        #                                                               width, 
        #                                                               height)
        self.pipeline_global, self.config_global = self.create_pipeline(serial_global, 
                                                                        width, 
                                                                        height)      
        
        # Start streaming
        profile_global = self.pipeline_global.start(self.config_global)
        color_stream_global = profile_global.get_stream(rs.stream.color)
        intr = color_stream_global.as_video_stream_profile().get_intrinsics()
        self.global_K = np.array([[intr.fx,  0, intr.ppx],
                                  [ 0, intr.fy, intr.ppy],
                                  [ 0,  0,  1]]) 
        device = profile_global.get_device()
        for sensor in device.query_sensors():
            name = sensor.get_info(rs.camera_info.name)
            print("Found sensor:", name)
            sensor.set_option(rs.option.frames_queue_size, 1) 
                # self.pipeline_global.stop()
        # profile_wrist =self.pipeline_wrist.start(self.config_wrist)
        # color_stream_wrist = profile_wrist.get_stream(rs.stream.color)
        # intr = color_stream_wrist.as_video_stream_profile().get_intrinsics()
        # self.wrist_K = np.array([[intr.fx,  0, intr.ppx],
        #                           [ 0, intr.fy, intr.ppy],
        #                           [ 0,  0,  1]])

        self.align_global = rs.align(rs.stream.color)
        # self.align_wrist = rs.align(rs.stream.color)
        # RL observation size (downsample target)
        self.obs_size = obs_size
        
    def create_pipeline(self, serial, width=640, height=480):
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 
                             width, 
                             height, 
                             rs.format.bgr8, 
                             30)
        config.enable_stream(rs.stream.depth, 
                             width, 
                             height, 
                             rs.format.z16, 
                             30)
        return pipeline, config
    
    def get_global_color_img(self):
        frames = self.pipeline_global.wait_for_frames()
        color_frame = frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())
        return color_image

    def get_observation(self):
        # Wait for a coherent pair of frames
        while True:

            global_frames = self.pipeline_global.wait_for_frames()
            color_global_frames = global_frames.get_color_frame()
            depth_global_frames = global_frames.get_depth_frame()
            aligned_global_frames = self.align_global.process(global_frames)
            if not color_global_frames or not depth_global_frames:
                continue
            
            color_global_frames = aligned_global_frames.get_color_frame()
            depth_global_frames = aligned_global_frames.get_depth_frame()
            color_global_images = np.asanyarray(color_global_frames.get_data())   # (480, 640, 3)
            depth_global_images = np.asanyarray(depth_global_frames.get_data())  # (480, 640)
            obs_global = np.dstack((color_global_images, 
                                    depth_global_images))
            # wrist_frames = self.pipeline_wrist.wait_for_frames()
            # aligned_wrist_frames = self.align_wrist.process(wrist_frames)
            # color_wrist_frames = wrist_frames.get_color_frame()
            # depth_wrist_frames = wrist_frames.get_depth_frame()           
            # color_wrist_frames = aligned_wrist_frames.get_color_frame()
            # depth_wrist_frames = aligned_wrist_frames.get_depth_frame()
            # color_wrist_images = np.asanyarray(color_wrist_frames.get_data())
            # depth_wrist_images = np.asanyarray(depth_wrist_frames.get_data())
            # obs_wrist = np.dstack((color_wrist_images,
            #                        depth_wrist_images))
            # obs = {"globa_color_obs":color_global_images,
            #        "global_depth_obs":depth_global_images,
            #        "wrist_color_obs":color_wrist_images,
            #        "wrist_depth_obs":depth_wrist_images,
            #        }
            obs = {"global_color_obs":color_global_images,
                "global_depth_obs":depth_global_images,}
            # self.pipeline_global.stop()
            return obs

    def release(self):
        self.pipeline_global.stop()
        self.pipeline_wrist.stop()
        print("[INFO] RealSense stopped.")

if __name__ == "__main__":
    config_file = "/home/xyc/Marslab/PreciseVLA/config/camera_config.yaml"
    cam = RealSenseCamera(config_file, width=640, height=480, obs_size=84)  # RL obs = 84x84

    try:
        while True:
            obs = cam.get_observation()
            if obs is not None:
                # print("Global Obs shape:", obs["globa obs"].shape)  # (480, 640, 4)
                # print("Wrist Obs shape:", obs["wrist obs"].shape)  # (480, 640, 4)
                cv2.imshow("Global RGB", obs["global_color_obs"])
                cv2.imshow("Global Depth", obs["global_depth_obs"])
                cv2.imshow("Wrist RGB", obs["wrist_color_obs"])
                cv2.imshow("Wrist Depth", obs["wrist_depth_obs"])
                if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                    break
    finally:
        cam.release()
        cv2.destroyAllWindows()
