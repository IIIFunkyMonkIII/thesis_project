import numpy as np
import pybullet
from pybullet_utils import bullet_client
import time
import meshcat
import zmq
from pathlib import Path
import time
from scipy import linalg
import importlib
import pkgutil
import traceback
import contextlib
import io
from scipy.spatial.transform import Rotation
import umsgpack
from project.browser import open_url_in_browser
from project.drone.drone import *
from project.drone.log import DroneSimStep
from project.drone.data_transfer_objects import DroneCommand,DroneDummyCommand


# Portions of this simulation environment are adapted from AE 353 course code
# originally developed by Professor Timothy Bretl.
# Original source: https://github.com/tbretl/ae353-sp25/tree/a47a2f0c3a1ad53bbeef2f8aede41f2cf92cdc89/projects/04_drone
# Used and adapted with permission for this thesis project.
class Simulator:
    def __init__(
            self,
            display_pybullet=False,
            seed=None,
            width=640,
            height=480,
        ):

        # Random number generator
        self.rng = np.random.default_rng(seed)

        # Size of display
        self.width = width
        self.height = height

        # Time step
        self.dt = 0.04
        
        self.BASE_DIR = Path(__file__).resolve().parent

        # Whether or not to error on controller print, timeout, or inactivity
        self.error_on_inactive = False

        # Create empty list of drones
        self.drones:list[DroneModel] = []
        self.max_num_drones = 2

        # Create empty list of views
        self.views = []
        self.display_meshcat = True

        # Connect to and configure pybullet
        self.display_pybullet = display_pybullet
        if self.display_pybullet:
            options = f'--width={width} --height={height}'
            self.bullet_client = bullet_client.BulletClient(
                connection_mode=pybullet.GUI,
                options=options,
            )
            self.bullet_client.configureDebugVisualizer(
                self.bullet_client.COV_ENABLE_GUI, 0,
            )
            # We only support a view from the start in pybullet
            self.bullet_client.resetDebugVisualizerCamera(
                5.,             # distance
                -90.,           # yaw
                -0.,            # pitch
                [0., 0., 1.],   # target
            )
            # Hack to get GUI to update on MacOS
            time.sleep(0.01)
            keys = self.bullet_client.getKeyboardEvents()
        else:
            self.bullet_client = bullet_client.BulletClient(
                connection_mode=pybullet.DIRECT,
            )
        self.bullet_client.setGravity(0, 0, -9.81)
        self.bullet_client.setPhysicsEngineParameter(
            fixedTimeStep=self.dt,
            numSubSteps=4,
            restitutionVelocityThreshold=0.05,
            enableFileCaching=0,
        )

        # Load platform
        # - Parameters
        self.platform_len_x = 40.
        self.platform_len_y = 30.
        self.offset_x = 0
        # - Platform
        self.platform_id = self.bullet_client.loadURDF(
            str(self.BASE_DIR/'urdf'/'platform.urdf'),
            basePosition=np.array([self.offset_x, 0., -5.]),
            baseOrientation=self.bullet_client.getQuaternionFromEuler([0., 0., 0.]),
            useFixedBase=1,
        )

        # Set contact parameters
        self.bullet_client.changeDynamics(self.platform_id, -1,
                lateralFriction=1.0,
                spinningFriction=0.0,
                rollingFriction=0.0,
                restitution=0.5,
                contactDamping=-1,
                contactStiffness=-1)
        
        # Parameters that govern applied force and torque
        #
        #  motor[0]: front (+z spin)
        #  motor[1]: rear (+z spin)
        #  motor[2]: left (-z spin)
        #  motor[3]: right (-z spin)
        #
        self.l = 0.175
        self.kF = 7e-6
        self.kM = 1e-7
        self.min_spin_rate = 100 # <-- rad/s
        self.max_spin_rate = 900 # <-- rad/s
        self.s_min = self.min_spin_rate**2
        self.s_max = self.max_spin_rate**2
        self.M = linalg.inv(np.array([[0., 0., self.kF * self.l, -self.kF * self.l],
                                      [-self.kF * self.l, self.kF * self.l, 0., 0.],
                                      [-self.kM, -self.kM, self.kM, self.kM],
                                      [self.kF, self.kF, self.kF, self.kF]]))
        
        # Parameters that govern inactivity (drone needs to move
        # outside a box of at least side length activity_d in past
        # activity_t seconds)
        self.activity_d = 0.1
        self.activity_t = 10.0
        self.activity_n = 1 + int(self.activity_t / self.dt)

        # Parameters that govern out-of-bounds
        self.bounds_d = 20.

    def clear_drones(self):
        self.meshcat_clear_drones()
        for drone in self.drones:
            self.bullet_client.removeBody(drone.id)
        self.drones = []

    def add_drone(self, name, color) -> DroneModel|None:
        if self.get_drone_by_name(name) is not None:
            raise Exception(f'drone with name "{name}" already exists')
        try:
            assert(len(color) == 3)
            color.append(1.)

            # load urdf
            id = self.bullet_client.loadURDF(
                str(self.BASE_DIR/'urdf'/'drone.urdf'),
                basePosition=np.array([0., 0., 0.3]),
                baseOrientation=self.bullet_client.getQuaternionFromEuler([0., 0., 0.]),
                useFixedBase=0,
                flags=(self.bullet_client.URDF_USE_IMPLICIT_CYLINDER  |
                        self.bullet_client.URDF_USE_INERTIA_FROM_FILE  ),
            )
            
            # map joint names to joint indices and link names to link indices
            joint_map = {}
            link_map = {}
            link_map['base'] = -1
            for joint_id in range(self.bullet_client.getNumJoints(id)):
                joint_name = self.bullet_client.getJointInfo(id, joint_id)[1].decode('UTF-8')
                link_name = self.bullet_client.getJointInfo(id, joint_id)[12].decode('UTF-8')
                if link_name == 'base':
                    raise Exception('cannot have a non-base link named "base"')
                joint_map[joint_name] = joint_id
                link_map[link_name] = joint_id

            # apply color and label
            self.bullet_client.changeVisualShape(id, link_map['base'], rgbaColor=color)

            # set contact parameters
            self.bullet_client.changeDynamics(
                id,
                link_map['base'],
                lateralFriction=1.0,
                spinningFriction=0.0,
                rollingFriction=0.0,
                restitution=0.5,
                contactDamping=-1,
                contactStiffness=-1)

            drone = DroneModel(
                id=id,
                name=name,                
                joint_map=joint_map,
                link_map=link_map,
                module=None
            )

            # add drone to meshcat
            self.meshcat_add_drone(drone)

            # add drone to list of drones
            self.drones.append(drone)

            return drone
        except Exception as err:
            print(f'Failed to add {name} because of the following error:')
            print(f'\n==========\n{traceback.format_exc()}==========\n')
    

    def disconnect(self):
        self.bullet_client.disconnect()

    def reset(
            self,
            initial_conditions=None,
            rpy_noise=0.01,
            linvel_noise=0.01,
            angvel_noise=0.01,
            pos_meas_noise=0.01,
            yaw_meas_noise=0.001,
            marker_noise=0.001,
        ):

        # Set marker noise
        self.marker_noise=marker_noise

        # Reset time
        self.max_time_steps = 0
        self.t = 0.

        # Do nothing else if there are no drones
        if len(self.drones) == 0:
            return

        # Create initial conditions if they haven't already been specified
        if initial_conditions is None:
            initial_conditions = {}
            # Try to find a place for each drone in the start ring
            # - this is what we would have done if there were more than two drones
            # p = self._get_points(len(self.drones), 0.25, 2.5)
            # - this is what we will do when we know there are at most two drones
            p = np.array([
                [0., 0.5], # left
                [0., -0.5], # right
            ])
            p = self.rng.choice(p, len(self.drones), replace=False)
            if p is None:
                raise Exception('Placement failed! Try again.')
            
            for drone, point in zip(self.drones, p.tolist()):
                # Initial state
                ic = {
                    'p_x': 0.0,
                    'p_y': 0.0,
                    'p_z': 0.3,
                    'roll': rpy_noise * self.rng.standard_normal(),
                    'pitch': rpy_noise * self.rng.standard_normal(),
                    'yaw': rpy_noise * self.rng.standard_normal(),
                    'v_x': linvel_noise * self.rng.standard_normal(),
                    'v_y': linvel_noise * self.rng.standard_normal(),
                    'v_z': linvel_noise * self.rng.standard_normal(),
                    'w_x': angvel_noise * self.rng.standard_normal(),
                    'w_y': angvel_noise * self.rng.standard_normal(),
                    'w_z': angvel_noise * self.rng.standard_normal(),
                }
                # Initial measurement
                ic['p_x_meas'] = ic['p_x'] + pos_meas_noise * self.rng.standard_normal()
                ic['p_y_meas'] = ic['p_y'] + pos_meas_noise * self.rng.standard_normal()
                ic['p_z_meas'] = ic['p_z'] + pos_meas_noise * self.rng.standard_normal()
                ic['yaw_meas'] = ic['yaw'] + yaw_meas_noise * self.rng.standard_normal()
                initial_conditions[drone.name] = ic
        else:
            # Check that each drone has a complete initial condition
            keys_needed = [
                'p_x',
                'p_y',
                'p_z',
                'yaw',
                'pitch',
                'roll',
                'v_x',
                'v_y',
                'v_z',
                'w_x',
                'w_y',
                'w_z',
                'p_x_meas',
                'p_y_meas',
                'p_z_meas',
                'yaw_meas',
            ]

            for drone in self.drones:
                if drone.name not in initial_conditions.keys():
                    raise Exception(f'If you specify initial conditions, you must specify them for all drones - they are missing for "{drone.name}".')
                for key in keys_needed:
                    if key not in initial_conditions[drone.name].keys():
                        raise Exception(f'If you specify initial conditions, you must specify all of them - "{key}" is missing for "{drone.name}".')
        
        # Set the initial state of each drone
        for drone in self.drones:
            # Get initial conditions
            ic = initial_conditions[drone.name]
            # Position and orientation
            pos = np.array([ic['p_x'], ic['p_y'], ic['p_z']])
            rpy = np.array([ic['roll'], ic['pitch'], ic['yaw']])
            ori = self.bullet_client.getQuaternionFromEuler(rpy)
            self.bullet_client.resetBasePositionAndOrientation(drone.id, pos, ori)
            # Linear and angular velocity
            R_body_in_world = np.reshape(np.array(self.bullet_client.getMatrixFromQuaternion(ori)), (3, 3))
            # - Define linear velocity in body frame
            v_body = np.array([
                ic['v_x'],
                ic['v_y'],
                ic['v_z'],
            ])
            # - Compute linear velocity in world frame
            v_world = R_body_in_world @ v_body
            # - Define angular velocity in body frame
            w_body = np.array([
                ic['w_x'],
                ic['w_y'],
                ic['w_z'],
            ])
            # - Compute angular velocity in world frame
            w_world = R_body_in_world @ w_body
            # - Set linear and angular velocity in world frame
            self.bullet_client.resetBaseVelocity(drone.id, linearVelocity=v_world, angularVelocity=w_world)

            # Actuator commands
            drone.u = np.zeros(4)

        # Update views
        self.meshcat_update()
        self.update_drone_views()

        # Update pybullet display, if necessary (hack to get GUI to update on MacOS)
        if self.display_pybullet:
            time.sleep(0.01)
            keys = self.bullet_client.getKeyboardEvents()

    def enforce_motor_limits(self, tau_x_des, tau_y_des, tau_z_des, f_z_des):
        # pack inputs into array
        u = np.array([tau_x_des, tau_y_des, tau_z_des, f_z_des])
        # compute and bound squared spin rates
        s = np.clip(self.M @ u, self.s_min, self.s_max)
        # recompute inputs
        u = linalg.solve(self.M, s)
        return u[0], u[1], u[2], u[3]
    
    def set_actuator_commands(self, tau_x_des, tau_y_des, tau_z_des, f_z_des, drone):
        tau_x, tau_y, tau_z, f_z = self.enforce_motor_limits(tau_x_des, tau_y_des, tau_z_des, f_z_des)
        drone.u = np.array([tau_x, tau_y, tau_z, f_z])
        return tau_x, tau_y, tau_z, f_z

    def get_sensor_measurements(self, drone):
        # Get marker positions
        pos, ori = self.bullet_client.getBasePositionAndOrientation(drone.id)
        p_body_in_world = np.array(pos)
        R_body_in_world = np.reshape(np.array(self.bullet_client.getMatrixFromQuaternion(ori)), (3, 3))
        a_in_body = np.array([self.l, 0., 0.])
        b_in_body = np.array([-self.l, 0., 0.])
        a_in_world = p_body_in_world + R_body_in_world @ a_in_body
        b_in_world = p_body_in_world + R_body_in_world @ b_in_body

        # Get measurements of marker positions
        pos_markers = np.concatenate([a_in_world, b_in_world]) + self.marker_noise * self.rng.standard_normal(6)

        return pos_markers
    
    def get_state(self, drone):
        pos, ori = self.bullet_client.getBasePositionAndOrientation(drone.id)
        rpy = self.bullet_client.getEulerFromQuaternion(ori)
        vel = self.bullet_client.getBaseVelocity(drone.id)
        v_world = np.array(vel[0])
        w_world = np.array(vel[1])
        R_body_in_world = np.reshape(np.array(self.bullet_client.getMatrixFromQuaternion(ori)), (3, 3))
        v_body = R_body_in_world.T @ v_world
        w_body = R_body_in_world.T @ w_world
        return np.array(pos), np.array(rpy), v_body, w_body
    
    def dump_data(self, drone, torques, force):
        pos, rpy, linvel, angvel = self.get_state(drone)
        pos_markers = self.get_sensor_measurements(drone)
        return DroneSimStep(
            pos=pos,
            rpy=rpy,
            linvel=linvel, 
            angvel=angvel,
            pos_markers=pos_markers,
            torques=torques, 
            force=force
            )

    def step(self, controller_commands: dict[str, DroneCommand]) -> dict[str, DroneSimStep]:
        """
        does one step in the simulation
        """
        data:dict[str, DroneSimStep] = {}
        for drone in self.drones:
            # link drone to controller commands
            # get actuator commands
            if drone.name in controller_commands:
                commands: DroneCommand = controller_commands[drone.name]
            else:
                commands = DroneDummyCommand() 

            try:
                (   
                    tau_x,
                    tau_y,
                    tau_z,
                    f_z
                ) = self.set_actuator_commands(
                    commands.tau_x ,
                    commands.tau_y,
                    commands.tau_z,
                    commands.f_z,
                    drone,
                )

            except Exception as err:
                print(f'\n==========\nerror on run of drone {drone.name} (turning it off):\n==========\n{traceback.format_exc()}==========\n')
                continue

            # apply rotor forces
            self.bullet_client.applyExternalForce(
                drone.id,
                drone.link_map['center_of_mass'],
                np.array([0., 0., drone.u[3]]),
                np.array([0., 0., 0.]),
                self.bullet_client.LINK_FRAME,
            )

            # apply rotor torques
            self.bullet_client.applyExternalTorque(
                drone.id,
                drone.link_map['center_of_mass'],
                np.array([drone.u[0], drone.u[1], drone.u[2]]),
                self.bullet_client.LINK_FRAME,
            )

            data[drone.name] = self.dump_data(
                drone=drone, 
                torques=(tau_x, tau_y, tau_z),
                force=f_z
                )

        # take a simulation step
        self.bullet_client.stepSimulation()

        return data

    def render(self):
        if self.display_meshcat:
            self.meshcat_update()
            self.update_drone_views()

    def is_out_of_bounds(self, pos):
        return self._drone_is_out_of_bounds(pos)

    def _drone_is_out_of_bounds(self, pos):
        if pos[0] <= self.offset_x - (self.platform_len_x / 2):
            return True
        if pos[0] >= self.offset_x + (self.platform_len_x / 2):
            return True
        if pos[1] <= - (self.platform_len_y / 2):
            return True
        if pos[1] >= (self.platform_len_y / 2):
            return True
        # (We assume that p_z is never less than zero,
        #  because of the ground.)
        if pos[2] >= self.bounds_d:
            return True
        return False
    
    def get_drone_by_name(self, name:str) -> DroneModel|None:
        for drone in self.drones:
            if drone.name == name:
                return drone
        return None

    def meshcat_snapshot(self, vis, timeout_seconds: float | None = None):
        # Get image from visualizer
        if timeout_seconds is None:
            rgba = np.asarray(vis.get_image())
        else:
            timeout_ms = max(1, int(timeout_seconds * 1000))
            socket = vis.window.zmq_socket
            previous_timeout = socket.getsockopt(zmq.RCVTIMEO)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            try:
                rgba = np.asarray(vis.get_image())
            except zmq.error.Again as exc:
                raise RuntimeError(
                    "Timed out waiting for a MeshCat frame capture. The browser "
                    f"client likely stopped responding while recording {vis.url()}."
                ) from exc
            finally:
                socket.setsockopt(zmq.RCVTIMEO, previous_timeout)

        # Shrink width and height to be multiples of 16
        height, width, channels = rgba.shape
        m = 16
        return np.ascontiguousarray(rgba[
            :(m * np.floor(height / m).astype(int)),
            :(m * np.floor(width / m).astype(int)),
            :,
        ])
    
    def snapshot(self, view_name, *, timeout_seconds: float | None = None):
        if not self.display_meshcat:
            raise Exception('display_meshcat must be True in order to take a snapshot')
        
        view = self.get_view_by_name(view_name)
        if view is None:
            raise Exception(f'there is no view with the name {view_name}')
        
        return self.meshcat_snapshot(
            view['vis'],
            timeout_seconds=timeout_seconds,
        )
    
    def _get_rep_grad(self, p, i, params):
        gradfrep = np.zeros(2)
        for j in range(p.shape[0]):
            if j != i:
                v = p[i] - p[j]
                vnorm = np.linalg.norm(v)
                d = vnorm
                dgrad = v / vnorm
                if (d <= params['brep']):
                    gradfrep += params['krep'] * ((1 / params['brep']) - (1 / d)) * (1 / (d ** 2)) * dgrad
        v = p[i]
        vnorm = np.linalg.norm(v)
        d = params['radius'] - vnorm
        dgrad = - v / vnorm
        if (d <= params['brep']):
            gradfrep += params['krep'] * ((1 / params['brep']) - (1 / d)) * (1 / (d ** 2)) * dgrad
        d = np.linalg.norm(gradfrep)
        if (d >= params['max_step']):
            gradfrep *= (params['max_step'] / d)
        return gradfrep

    
    def _get_step(self, p, params):
        dp = []
        for i in range(p.shape[0]):
            dp.append(- params['kdes'] * self._get_rep_grad(p, i, params))
        return np.array(dp)

    
    def _get_dmin_for_point(self, p, j, params):
        dmin = params['radius'] - np.linalg.norm(p[j])
        for i in range(p.shape[0]):
            if i != j:
                d = np.linalg.norm(p[i] - p[j])
                if d < dmin:
                    dmin = d
        return dmin

    
    def _get_dmin(self, p, params):
        dmin = np.inf
        for i in range(p.shape[0]):
            d = self._get_dmin_for_point(p, i, params)
            if d < dmin:
                dmin = d
        return dmin
    
    def _wxyz_from_xyzw(self, xyzw):
        return np.roll(xyzw, 1)

    
    def _convert_color(self, rgba):
        color = int(rgba[0] * 255) * 256**2 + int(rgba[1] * 255) * 256 + int(rgba[2] * 255)
        opacity = rgba[3]
        transparent = opacity != 1.0
        return {
            'color': color,
            'opacity': opacity,
            'transparent': transparent,
        }
    
    
    def meshcat_lights(self, vis):
        # As of 1/21/2025, meshcat-python has a bug that does not allow
        # setting a property with characters that aren't all lower-case.
        # The reason is that, prior to sending commands, the name of the
        # property is converted to lower-case. So, we will DIY it here.

        lights = [
            'SpotLight',
            'PointLightNegativeX',
            'PointLightPositiveX',
        ]
        intensity = 0.5
        distance = 50
        for light in lights:
            vis[f'/Lights/{light}'].set_property('visible', True)
            vis[f'/Lights/{light}/<object>'].set_property('intensity', intensity)
            vis[f'/Lights/{light}/<object>'].set_property('distance', distance)
            cmd_data = {
                u'type': u'set_property',
                u'path': vis[f'/Lights/{light}/<object>'].path.lower(),
                u'property': u'castShadow',
                u'value': True,
            }
            vis.window.zmq_socket.send_multipart([
                cmd_data['type'].encode('utf-8'),
                cmd_data['path'].encode('utf-8'),
                umsgpack.packb(cmd_data),
            ])
            res = vis.window.zmq_socket.recv()
            if res != b'ok':
                raise Exception(f'bad result on meshcat_lights() for light "{light}": {res}')
        
        vis['/Lights/SpotLight/<object>'].set_property('position', [-3., 0., 6.])
        vis['/Lights/PointLightPositiveX/<object>'].set_property('position', [self.offset_x + 5., 10., 10.])
        vis['/Lights/PointLightNegativeX/<object>'].set_property('position', [self.offset_x + 5., -10., 10.])

    
    def meshcat_add_drone(self, drone:DroneModel):
        for view in self.views:
            self._meshcat_add_drone(view['vis'], drone)
    
    
    def _meshcat_add_drones(self, vis):
        for drone in self.drones:
            self._meshcat_add_drone(vis, drone)

    
    def _meshcat_add_drone(self, vis, drone:DroneModel):
        vis['scene']['drones'][drone.name].set_transform(meshcat.transformations.identity_matrix())
        
        links = []
        for s in self.bullet_client.getVisualShapeData(drone.id):
            link_id = s[1]
            stl_filename = s[4].decode('UTF-8')
            scale = s[3]
            color = self._convert_color(s[7])

            # It is only possible to ask pybullet for the name of non-base links
            is_base = (link_id == -1)
            if is_base:
                link_name = 'base'
            else:
                joint_info = self.bullet_client.getJointInfo(drone.id, link_id)
                link_name = joint_info[12].decode('UTF-8')
            
            links.append({
                'name': link_name,
                'id': link_id,
                'scale': scale,
                'is_base': is_base,
            })

            vis['scene']['drones'][drone.name][link_name].set_object(
                meshcat.geometry.StlMeshGeometry.from_file(stl_filename),
                meshcat.geometry.MeshPhongMaterial(
                    color=color['color'],
                    transparent=color['transparent'],
                    opacity=color['opacity'],
                    reflectivity=0.8,
                )
            )
            
            # - Transform
            pos = s[5]
            ori = s[6]
            T = meshcat.transformations.quaternion_matrix(self._wxyz_from_xyzw(ori))
            T[:3, 3] = np.array(pos)[:3]
            S = np.diag(np.concatenate((scale, [1.0])))
            vis['scene']['drones'][drone.name][link_name].set_transform(T @ S)

        drone.set_links(links)


    def meshcat_clear_drones(self):
        for view in self.views:
            self._meshcat_clear_drones(view['vis'])

    
    def _meshcat_clear_drones(self, vis):
        vis['scene']['drones'].delete()

    
    def meshcat_init(self, wait_for_client_timeout: float | None = None):
        # Create a visualizer
        vis = meshcat.Visualizer()
        if not open_url_in_browser(vis.url()):
            print(
                "Automatic browser open failed. "
                f"Open the visualizer manually at {vis.url()}",
            )

        # Wait until the server connects to a browser window (if you
        # don't do this, then sometimes changes to the camera do not
        # get made correctly)
        if wait_for_client_timeout is None:
            vis.wait()
        else:
            timeout_ms = max(1, int(wait_for_client_timeout * 1000))
            socket = vis.window.zmq_socket
            previous_timeout = socket.getsockopt(zmq.RCVTIMEO)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            try:
                vis.wait()
            except zmq.error.Again as exc:
                raise RuntimeError(
                    "Timed out waiting for a MeshCat browser client while setting "
                    f'up view recording. Open the visualizer at {vis.url()} and retry.'
                ) from exc
            finally:
                socket.setsockopt(zmq.RCVTIMEO, previous_timeout)

        # Make sure everything has been deleted from the visualizer
        vis.delete()

        # Base for everything 
        vis['scene'].set_transform(meshcat.transformations.identity_matrix())

        # Add platform
        s = self.bullet_client.getVisualShapeData(self.platform_id)[0]
        if s[1] != -1:
            raise Exception('bad platform link id')
        stl_filename = s[4].decode('UTF-8')
        scale = s[3]
        color = self._convert_color(s[7])
        # - Object
        vis['scene']['platform'].set_object(
            meshcat.geometry.StlMeshGeometry.from_file(stl_filename),
            meshcat.geometry.MeshPhongMaterial(
                color=color['color'],
                transparent=color['transparent'],
                opacity=color['opacity'],
                reflectivity=0.8,
            )
        )
        # - Transform
        pos_and_ori = self.bullet_client.getBasePositionAndOrientation(self.platform_id)
        pos = pos_and_ori[0]
        ori = pos_and_ori[1]
        S = np.diag(np.concatenate((scale, [1.0])))
        T = meshcat.transformations.quaternion_matrix(self._wxyz_from_xyzw(ori))
        T[:3, 3] = np.array(pos)[:3]
        vis['scene']['platform'].set_transform(T @ S)

        # Turn off grid
        vis['/Grid'].set_property('visible', False)

        # Set background color
        vis['/Background'].set_property('top_color', [0, 0, 1])
        vis['/Background'].set_property('bottom_color', [0.95, 0.80, 0.60])

        # Add lights
        self.meshcat_lights(vis)

        return vis
    
    
    def meshcat_update(self):
        for view in self.views:
            self._meshcat_update(view['vis'])

    
    def _meshcat_update(self, vis):
        # Drones (relative to scene)
        for drone in self.drones:
            pos, ori = self.bullet_client.getBasePositionAndOrientation(drone.id)
            T = meshcat.transformations.quaternion_matrix(self._wxyz_from_xyzw(ori))
            T[:3, 3] = np.array(pos)[:3]
            vis['scene']['drones'][drone.name].set_transform(T)
    
    
    def get_view_by_name(self, view_name):
        for view in self.views:
            if view['name'] == view_name:
                return view
        return None
    
    
    def remove_view(self, view_name):
        # Get the view to remove
        view = self.get_view_by_name(view_name)
        if view is None:
            raise Exception(f'there is no view with the name {view_name}')
        url = view['vis'].url()
        
        # Close the zmq server that supports this view so it can be reused
        view['vis'].window.server_proc.kill()
        view['vis'].window.server_proc.wait()

        # Remove the view from the list of views
        self.views.remove(view)
        print(f'Removed view "{view_name}" at url "{url}"')

    
    def add_view(
            self,
            view_name,
            view_type,
            fov=60,
            wait_for_client_timeout: float | None = None,
        ):
        view = self.get_view_by_name(view_name)
        if view is not None:
            raise Exception(f'there is already a view with the name {view_name}')

        if view_type == 'start':
            pos = [-2., 0., 2.]
            target = [0., 0., 2.]
        elif view_type == 'back':
            pos = [self.offset_x + (self.platform_len_x / 2), 0., 6.]
            target = [self.offset_x, 0., 0.]
        else:
            raise Exception(f'Unknown view type: {view_type}')

        # Create visualizer
        vis = self.meshcat_init(wait_for_client_timeout=wait_for_client_timeout)
        self._meshcat_add_drones(vis)
        self._meshcat_update(vis)
        
        # Set camera field of view
        vis['/Cameras/default/rotated/<object>'].set_property('fov', fov)

        # Create view
        view = {
            'name': view_name,
            'type': view_type,
            'vis': vis,
            'pos': pos,
            'target': target,
        }

        # Reset view
        self._reset_view(view)
        
        # Append view to list
        self.views.append(view)
    
    def add_drone_view(self, view_name, drone_name, yaw=0., pitch=15., distance=2., fov=60):
        view = self.get_view_by_name(view_name)
        if view is not None:
            raise Exception(f'there is already a view with the name {view_name}')
        
        drone = self.get_drone_by_name(drone_name)
        if drone is None:
            raise Exception(f'there is no drone with the name {drone_name}')
        
        # Create visualizer
        vis = self.meshcat_init()
        self._meshcat_add_drones(vis)
        self._meshcat_update(vis)

        # Set camera field of view
        vis['/Cameras/default/rotated/<object>'].set_property('fov', fov)

        # Create view
        view = {
            'name': view_name,
            'type': 'drone',
            'vis': vis,
            'drone_name': drone_name,
            'yaw': yaw,
            'pitch': pitch,
            'distance': distance,
        }

        # Reset view
        self._reset_view(view)

        # Append view to list
        self.views.append(view)

    def update_drone_views(self):
        for view in self.views:
            if view['type'] == 'drone':
                self._reset_view(view)
    
    def reset_views(self):
        for view in self.views:
            self._reset_view(view)

    
    def _reset_view(self, view):
        if view['type'] in ['start', 'back']:
            view['vis'].set_cam_pos(view['pos'])
            view['vis'].set_cam_target(view['target'])
            pass
        elif view['type'] == 'drone':
            drone = self.get_drone_by_name(view['drone_name'])

            # If the drone does not exist, remove the view associated with it
            if drone is None:
                print(f'WARNING: drone "{view['drone_name']}" does not exist, so the associated')
                print(f'         view with name "{view['name']}" will be removed')
                self.remove_view(view['name'])
                return
        else:
            raise Exception(f'Unknown view type: {view['type']}')
    
    def enable_views(self):
        self.display_meshcat = True

    def disable_views(self):
        self.display_meshcat = False
