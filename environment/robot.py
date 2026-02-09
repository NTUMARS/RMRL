from xarm.wrapper import XArmAPI
import time
ip = "192.168.1.221"

class Robot():
    def __init__(self, ip, urdf=None):
        self.ip = ip
        self.urdf = urdf

class Pos():
    def __init__(self, x, y, z, roll, pitch, yaw):
        self.x = x
        self.y = y
        self.z = z
        self.roll = roll
        self.pitch = pitch
        self.yaw = yaw

class XArm(Robot):
    def __init__(self, ip="192.168.1.221", urdf=None, gripper=True):
        super().__init__(ip, urdf)
        self.arm = XArmAPI(ip)
        self.arm.connect()
        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0)  # Set to joint mode
        self.arm.set_state(state=0)  # Set to ready state
        self.arm.set_gripper_enable(enable=gripper)
        self.gripper = Gripper(self) if gripper else None
        
    def move_to_joint_positions(self, positions, speed=100):
        self.arm.set_joint_positions(positions, speed=speed)
    
    def move_to_target(self, target, speed=100):
        self.arm.set_position(*target, speed=speed, wait=True)
        time.sleep(1)
    def move_to_home(self):
        self.arm.move_gohome(wait=True)

    def close(self):
        self.arm.disconnect()
    
    def toPos(self, pos):
        p = pos[1]
        return Pos(p[0], p[1], p[2], p[3], p[4], p[5])
    def go(self, pos:Pos):
        self.arm.set_position(x=pos.x, 
                              y=pos.y, 
                              z=pos.z, 
                              roll=pos.roll, 
                              pitch=pos.pitch, 
                              yaw=pos.yaw, 
                              speed=100, 
                              wait=True)
    
    def increase_z(self, inc):
        cur_pos = self.arm.get_position()
        pos =self.toPos(cur_pos)
        pos.z = pos.z + inc
        self.go(pos)
        time.sleep(1)

class Gripper():
    def __init__(self, robot):
        self.robot = robot
    
    def open(self):
        self.robot.arm.set_gripper_position(100, wait=True)
        time.sleep(1)
        _, error_flag = self.robot.arm.get_bio_gripper_error()
        if error_flag!=0:
            self.robot.increase_z(40)
            print("Gripper open error")
            clean_flag = self.robot.arm.clean_bio_gripper_error()
            if clean_flag==0:
                print("Gripper error cleared")
                self.open()
                return False
            else:
                print("Gripper error not cleared")
                self.robot.close()
                print("Robot connection closed")
                return False
        return True
    def close(self):
        self.robot.arm.set_gripper_position(0, wait=True)
        time.sleep(1)
        _, error_flag = self.robot.arm.get_bio_gripper_error()
        if error_flag!=0:
            self.robot.increase_z(40)
            print("Gripper close error")
            clean_flag = self.robot.arm.clean_bio_gripper_error()
            if clean_flag==0:
                print("Gripper error cleared")
                self.close()
                return False
            else:
                print("Gripper error not cleared")
                self.robot.close()
                print("Robot connection closed")
                return False
        return True