import numpy as np
import time
import cv2

PiperSDK = None

try:
    from piper_sdk import C_PiperInterface_V2
    PiperSDK = C_PiperInterface_V2
except ImportError:
    C_PiperInterface_V2 = None

try:
    from Camera_Module import DepthCameraModule
except ImportError:
    print("警告：Camera_Module 未找到，相机功能不可用")
    DepthCameraModule = None


class PiperRobot:
    def __init__(self, camera_width=256, camera_height=256, connect_robot=True):
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.connect_robot = connect_robot
        
        self.piper = None
        # 【关键修改】夹爪初始状态：张开（对齐 manual_collect.py）
        self.gripper_pos = 0.08  # 0.08m = 张开，0.0m = 闭合

        # 【关键修改】机械臂初始位姿：完全复制 manual_collect.py
        self.factor = 1000
        self.current_end_pos = np.array([300.614 / 1000.0, -12.185 / 1000.0, 282.341 / 1000.0])  # mm → m
        self.current_end_rpy = np.array([-179.351 * np.pi / 180.0, 23.933 * np.pi / 180.0, 177.934 * np.pi / 180.0])  # 度 → 弧度
        
        if connect_robot:
            if PiperSDK is None:
                raise ImportError("未安装 piper_sdk，无法连接真实 Piper 机械臂。")
            self.piper = C_PiperInterface_V2("can0")
            self.piper.ConnectPort()
            while not self.piper.EnablePiper():
                time.sleep(0.01)

            # 【关键修改】初始化夹爪为张开
            self.piper.GripperCtrl(round(0.08 * 1000 * 1000), 1000, 0x01, 0)

            # 【关键修改】初始化机械臂到 manual_collect.py 初始位姿
            self.piper.MotionCtrl_2(0x01, 0x00, 100, 0x00)
            X = round(300.614 * self.factor)
            Y = round(-12.185 * self.factor)
            Z = round(282.341 * self.factor)
            RX = round(-179.351 * self.factor)
            RY = round(23.933 * self.factor)
            RZ = round(177.934 * self.factor)
            self.piper.EndPoseCtrl(X, Y, Z, RX, RY, RZ)
            time.sleep(0.1)
            print("[INFO] 机械臂连接成功（初始位姿已对齐 manual_collect.py）")
        
        self.camera = None
        if DepthCameraModule is None:
            raise ImportError("未找到 Camera_Module.DepthCameraModule，无法初始化真实相机。")
        self.camera = DepthCameraModule(
            color_width=640,
            color_height=480,
            depth_width=640,
            depth_height=480,
            fps=30
        )
        
    def get_end_effector_pos(self):
        if self.piper is not None:
            try:
                end_pose = self.piper.GetArmEndPoseMsgs()
                self.current_end_pos = np.array([
                    end_pose.end_pose.X_axis / 1000.0,
                    end_pose.end_pose.Y_axis / 1000.0,
                    end_pose.end_pose.Z_axis / 1000.0
                ])
            except Exception as e:
                print(f"获取末端位置错误：{e}")
        return self.current_end_pos.copy()
    
    def set_end_pose(self, end_pos, rpy=None, gripper_pos=None):
        end_pos = np.array(end_pos)
        
        if rpy is not None:
            self.current_end_rpy = np.array(rpy)
        
        if gripper_pos is not None:
            self.gripper_pos = gripper_pos
        
        if self.piper is not None:
            try:
                factor = 1000
                
                X = round(end_pos[0] * 1000.0)
                Y = round(end_pos[1] * 1000.0)
                Z = round(end_pos[2] * 1000.0)
                RX = round(self.current_end_rpy[0] * factor)
                RY = round(self.current_end_rpy[1] * factor)
                RZ = round(self.current_end_rpy[2] * factor)
                
                # 【关键修改】夹爪控制：对齐 manual_collect.py 的数值范围
                gripper_cmd = round(abs(self.gripper_pos) * 1000 * 1000)
                
                self.piper.MotionCtrl_2(0x01, 0x00, 100, 0x00)
                self.piper.EndPoseCtrl(X, Y, Z, RX, RY, RZ)
                self.piper.GripperCtrl(gripper_cmd, 1000, 0x01, 0)
                
                time.sleep(0.1)
                
            except Exception as e:
                print(f"设置末端姿态错误：{e}")
                import traceback
                traceback.print_exc()
        
        self.current_end_pos = end_pos.copy()
    
    def get_camera_image(self):
        try:
            color_array_rgb, _ = self.camera.get_frame()
            if color_array_rgb is not None:
                resized = cv2.resize(color_array_rgb, (self.camera_width, self.camera_height))
                return resized
        except Exception:
            pass
        return np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
            
    def reset(self):
        """【关键修改】重置函数：完全对齐 manual_collect.py 的初始状态"""
        # 重置夹爪为张开
        self.gripper_pos = 0.08  # 0.08m = 张开

        if self.piper is not None:
            print("[Reset] 机械臂回到 manual_collect.py 初始位置...")
            # 【关键修改】使用 manual_collect.py 的初始位姿
            initial_pos = np.array([300.614 / 1000.0, -12.185 / 1000.0, 282.341 / 1000.0])
            initial_rpy = np.array([-179.351 * np.pi / 180.0, 23.933 * np.pi / 180.0, 177.934 * np.pi / 180.0])
            self.set_end_pose(initial_pos, initial_rpy, gripper_pos=0.08)  # 夹爪张开
            time.sleep(1.5)
            print("[Reset] 机械臂已回到 manual_collect.py 初始位置（夹爪张开）")
            
    def step(self, action, dt=0.01):
        action = np.clip(action, -1.0, 1.0)
        
        pos_delta = action[:3] * 0.02
        new_end_pos = self.current_end_pos + pos_delta
        
        # 夹爪动作：对齐 manual_collect.py 的归一化逻辑
        gripper_pos = (action[3] + 1.0) / 2.0 * 0.08  # [-1,1] → [0, 0.08]
        
        self.set_end_pose(new_end_pos, gripper_pos=gripper_pos)
        time.sleep(dt)
    
    def close(self):
        if self.piper is not None:
            try:
                self.piper.DisconnectPort()
            except:
                pass
        if self.camera is not None:
            try:
                self.camera.stop()
            except:
                pass
