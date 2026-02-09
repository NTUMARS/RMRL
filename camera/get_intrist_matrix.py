import pyrealsense2 as rs
import numpy as np

# 创建管道
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 分辨率要和你用的匹配
profile = pipeline.start(config)

# 获取相机内参
intrinsics = profile.get_stream(rs.stream.color) \
                    .as_video_stream_profile() \
                    .get_intrinsics()

# 构建 K 矩阵
K = np.array([
    [intrinsics.fx, 0, intrinsics.ppx],
    [0, intrinsics.fy, intrinsics.ppy],
    [0, 0, 1]
])

print("Camera Intrinsics K:\n", K)

pipeline.stop()