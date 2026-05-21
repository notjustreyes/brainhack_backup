import asyncio
import time
import cv2
import numpy as np
from typing import TypedDict, Optional, cast

from mavsdk import System
from mavsdk.offboard import PositionNedYaw, OffboardError

# Gazebo Transport
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image

# Custom Modules (Expected in the same directory)
from depth_receiver import DepthReceiver
from AvoidancePlanner import AvoidancePlanner
from Detector import Detector

# --- CONFIGURATION CONSTANTS ---
RGB_CAMERA_TOPIC = "/world/roboverse/model/x500_vision/model/camera/link/camera/sensor/camera/image"
DEPTH_CAMERA_TOPIC = "/depth_camera"
CONNECTION_TIMEOUT = 15.0   # Seconds to wait for MAVLink/Telemetry initialization
TAKEOFF_ALTITUDE = 5.0      # Target climb height in meters
TAKEOFF_TIMEOUT = 30.0      # Maximum time allowed to reach takeoff altitude
ROTATION_TIMEOUT = 8.0      # Maximum time allowed to complete a 90-degree turn

class AvoidanceInfo(TypedDict, total=False):
    blocked: bool
    environment: str
    clearance: dict

class MissionComputer:
    def __init__(self):
        self.drone = System()
        
        # Instantiate custom perception and planning modules
        self.receiver = DepthReceiver(DEPTH_CAMERA_TOPIC)
        self.planner = AvoidancePlanner()
        self.detector = Detector(
            model_path="yolov10n.pt",
            confidence_threshold=0.6,
            callback=self.on_detection,
            save_dir="./detections"
        )
        
        self.gz_node = Node()
        
        # Concurrency & Async Primitives (Initialized dynamically in connect_drone)
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.pose_lock: Optional[asyncio.Lock] = None
        self.telemetry_started: Optional[asyncio.Event] = None
        self.att_started: Optional[asyncio.Event] = None
        
        # Local state representations
        self.pose = {'north': 0.0, 'east': 0.0, 'down': 0.0, 'yaw': 0.0}
        self.target_yaw = 0.0

    def on_detection(self, detections, _, context):
        """Callback for YOLO detections."""
        try:
            detected_classes = [d['class_name'] for d in detections]
            if detected_classes:
                print(f"[YOLO] Detected at {context['timestamp']}: {detected_classes}")
        except Exception as e:
            print(f"[Error] Detection callback failed: {e}")

    def image_callback(self, msg: Image):
        """Callback for Gazebo RGB camera stream. Runs on Gazebo's isolated C++ thread pool."""
        try:
            # Prevent reshape dimension corruption by enforcing 3-channel layout expectations
            expected_step = msg.width * 3
            if msg.step != expected_step:
                print(f"[Warning] Invalid frame format. Expected step {expected_step}, got {msg.step}")
                return

            frame = np.frombuffer(msg.data, dtype=np.uint8)
            frame = frame.reshape((msg.height, msg.width, 3))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Resolve cross-thread boundary bugs by safely dispatching payload execution to the asyncio event loop
            if self.loop is not None and self.loop.is_running():
                self.loop.call_soon_threadsafe(
                    self._submit_to_detector, frame_bgr, time.time()
                )
        except Exception as e:
            print(f"[Error] Image callback failed: {e}")

    def _submit_to_detector(self, frame, timestamp: float):
        """Helper handler executing within the strict asyncio thread context."""
        self.detector.submit_image(frame, context={"timestamp": timestamp})

    async def connect_drone(self):
        """Initializes async primitives on the running loop and establishes MAVLink connections."""
        self.loop = asyncio.get_running_loop()
        self.pose_lock = asyncio.Lock()
        self.telemetry_started = asyncio.Event()
        self.att_started = asyncio.Event()

        print("[System] Connecting to drone via MAVLink...")
        await self.drone.connect(system_address="udp://:14540")

        try:
            print("[System] Waiting for drone connection state...")
            async def wait_for_connection():
                async for state in self.drone.core.connection_state():
                    if state.is_connected:
                        return
            await asyncio.wait_for(wait_for_connection(), timeout=CONNECTION_TIMEOUT)

            print("[System] Waiting for EKF/Global position lock...")
            async def wait_for_health():
                async for health in self.drone.telemetry.health():
                    if health.is_global_position_ok and health.is_home_position_ok:
                        return
            await asyncio.wait_for(wait_for_health(), timeout=CONNECTION_TIMEOUT)
            
        except asyncio.TimeoutError:
            raise RuntimeError("Drone hardware connection or EKF health check timed out.")

    async def arm_and_takeoff(self):
        """Executes arming and takeoff commands with strict timeout guards."""
        print("[System] Arming and initiating takeoff sequence...")
        await self.drone.action.arm()
        await self.drone.action.set_takeoff_altitude(TAKEOFF_ALTITUDE)
        await self.drone.action.takeoff()
        
        print("[System] Climbing to target altitude...")
        
        async def check_altitude_climb():
            while True:
                async with self.pose_lock:
                    current_alt = -self.pose['down'] # Invert NED Down coordinate
                
                if current_alt >= (TAKEOFF_ALTITUDE - 0.2):
                    print(f"[System] Takeoff altitude reached: {current_alt:.1f}m")
                    return
                await asyncio.sleep(0.5)

        try:
            await asyncio.wait_for(check_altitude_climb(), timeout=TAKEOFF_TIMEOUT)
        except asyncio.TimeoutError:
            raise RuntimeError("Takeoff timed out. Physical drone or simulator physics may be stuck.")

    async def start_telemetry(self):
        """Concurrent background tracking task parsing incoming position and orientation packets."""
        async def update_pos():
            first_packet = True
            async for pos_vel in self.drone.telemetry.position_velocity_ned():
                async with self.pose_lock:
                    self.pose['north'] = pos_vel.position.north_m
                    self.pose['east'] = pos_vel.position.east_m
                    self.pose['down'] = pos_vel.position.down_m
                if first_packet:
                    self.telemetry_started.set()
                    first_packet = False

        async def update_att():
            first_att = True
            async for attitude in self.drone.telemetry.attitude_euler():
                async with self.pose_lock:
                    self.pose['yaw'] = attitude.yaw_deg
                if first_att:
                    self.att_started.set()
                    first_att = False

        await asyncio.gather(update_pos(), update_att())

    async def rotate_next_direction(self):
        """Performs a 90-degree closed-loop turn with an internal timeout safety fallback."""
        print("[Planner] Path blocked! Initiating 90-degree rotation...")
        self.target_yaw = (self.target_yaw + 90.0) % 360.0
        
        async with self.pose_lock:
            current_north = self.pose['north']
            current_east = self.pose['east']
            current_down = self.pose['down']

        await self.drone.offboard.set_position_ned(
            PositionNedYaw(current_north, current_east, current_down, self.target_yaw)
        )
        
        start_time = time.time()
        while True:
            async with self.pose_lock:
                current_yaw = self.pose['yaw']
            
            # Calculate absolute angular error considering 360 wrap-arounds
            diff = abs((current_yaw - self.target_yaw + 180) % 360 - 180)
            if diff < 5.0: 
                print(f"[Planner] Rotation complete. New heading: {self.target_yaw:.1f}°")
                break
                
            if (time.time() - start_time) > ROTATION_TIMEOUT:
                print(f"[Warning] Rotation timed out! Forcing next step at heading: {current_yaw:.1f}°")
                break
                
            await asyncio.sleep(0.1)

    async def run_mission(self):
        """Main operational cycle executing autonomous navigation and collision avoidance mapping."""
        async with self.pose_lock:
            self.target_yaw = self.pose['yaw']
            initial_setpoint = PositionNedYaw(
                self.pose['north'], self.pose['east'], self.pose['down'], self.target_yaw
            )
            
        # PX4 Handshake Protocol: Stream active setpoints BEFORE triggering offboard execution mode
        print("[System] Priming PX4 offboard stream (1 second of pre-flight setpoints)...")
        for _ in range(10):
            await self.drone.offboard.set_position_ned(initial_setpoint)
            await asyncio.sleep(0.1)

        print("[System] Requesting transition to Offboard mode...")
        try:
            await self.drone.offboard.start()
        except OffboardError as error:
            print(f"[Error] Offboard mode transition rejected by PX4: {error}")
            await self.drone.action.land()
            return

        print("[System] Offboard mode active. Beginning exploration loop.")
        
        try:
            while True:
                depth_frame = self.receiver.get_frame()
                
                if depth_frame is not None:
                    async with self.pose_lock:
                        pose_copy = self.pose.copy()

                    # Idiomatic layout unpacking with typing.cast for explicit type safety
                    north, east, down, raw_info = self.planner.compute_position_ned(
                        depth_frame, pose_copy, step_size=1.5
                    )
                    info = cast(AvoidanceInfo, raw_info)
                    
                    if info.get('blocked', False):
                        await self.rotate_next_direction()
                    else:
                        target_pos = PositionNedYaw(north, east, down, self.target_yaw)
                        await self.drone.offboard.set_position_ned(target_pos)
                
                await asyncio.sleep(0.1)
                
        except KeyboardInterrupt:
            print("[System] Mission manually interrupted by operator.")
        finally:
            print("[System] Dropping out of offboard mode and commanding landing sequence...")
            try:
                await self.drone.offboard.stop()
            except Exception:
                pass
            await self.drone.action.land()


async def main():
    mc = MissionComputer()
    mc.gz_node.subscribe(Image, RGB_CAMERA_TOPIC, mc.image_callback)

    telemetry_task = None
    
    try:
        # Establish structural pipeline links
        await mc.connect_drone()
        
        # Spawn asynchronous telemetry threads early so values propagate concurrently
        telemetry_task = asyncio.create_task(mc.start_telemetry())
        
        # Synchronize and verify streams have data ready before starting physical flight motions
        print("[System] Synchronizing Position and Attitude telemetry pipelines...")
        await asyncio.wait_for(
            asyncio.gather(
                mc.telemetry_started.wait(), 
                mc.att_started.wait()
            ),
            timeout=CONNECTION_TIMEOUT
        )
        print("[System] Telemetry pipelines online. Safe to execute movements.")
        
        # Takeoff and begin execution loop
        await mc.arm_and_takeoff()
        await mc.run_mission()
        
    except Exception as e:
        print(f"[Mission Aborted] Critical system error encountered: {e}")
        print("[System] Triggering global emergency landing fallback...")
        try:
            await mc.drone.action.land()  
        except Exception as landing_err:
            print(f"[Critical] Emergency landing fail-safe rejected: {landing_err}")
        
    finally:
        # Cleanup background loops cleanly to prevent task leaks
        if telemetry_task is not None:
            telemetry_task.cancel()
            try:
                await telemetry_task
            except asyncio.CancelledError:
                pass
        print("[System] Core systems closed. Shutdown complete.")

if __name__ == "__main__":
    asyncio.run(main())