import numpy as np
import sympy as sp
from scipy import linalg
from project.controller.base_class import BaseController, ControlObservation
from project.drone.log import DroneControllerStep
from project.drone.data_transfer_objects import DroneCommand


# ---------------------------------------------------------------------
# Parameters (numeric -> SymPy exact-ish constants for symbolic derivations)
# ---------------------------------------------------------------------

PARAMS = {
    "m": 0.5,
    "Jx": 0.0023,
    "Jy": 0.0023,
    "Jz": 0.0040,
    "l": 0.175,
    "g": 9.81,
}

mass = sp.nsimplify(PARAMS["m"])
jx = sp.nsimplify(PARAMS["Jx"])
jy = sp.nsimplify(PARAMS["Jy"])
jz = sp.nsimplify(PARAMS["Jz"])
arm = sp.nsimplify(PARAMS["l"])
grav = sp.nsimplify(PARAMS["g"])
J = sp.diag(jx, jy, jz)


# ---------------------------------------------------------------------
# Symbolic variables
# ---------------------------------------------------------------------

# Position (world frame)
p_x, p_y, p_z = sp.symbols("p_x p_y p_z")

# Orientation (yaw, pitch, roll)
psi, theta, phi = sp.symbols("psi theta phi")

# Linear velocity (body frame)
v_x, v_y, v_z = sp.symbols("v_x v_y v_z")
v_b = sp.Matrix([v_x, v_y, v_z])

# Angular velocity (body frame)
w_x, w_y, w_z = sp.symbols("w_x w_y w_z")
w_b = sp.Matrix([w_x, w_y, w_z])

# Inputs: torques + collective thrust
tau_x, tau_y, tau_z = sp.symbols("tau_x tau_y tau_z")
f_z = sp.symbols("f_z")

tau_b = sp.Matrix([tau_x, tau_y, tau_z])


# ---------------------------------------------------------------------
# Rotation matrices: R_body_in_world = Rz(psi) * Ry(theta) * Rx(phi)
# ---------------------------------------------------------------------

Rz = sp.Matrix([
    [sp.cos(psi), -sp.sin(psi), 0],
    [sp.sin(psi),  sp.cos(psi), 0],
    [0, 0, 1],
])
Ry = sp.Matrix([
    [sp.cos(theta), 0, sp.sin(theta)],
    [0, 1, 0],
    [-sp.sin(theta), 0, sp.cos(theta)],
])
Rx = sp.Matrix([
    [1, 0, 0],
    [0, sp.cos(phi), -sp.sin(phi)],
    [0, sp.sin(phi),  sp.cos(phi)],
])

R_body_in_world = Rz @ Ry @ Rx


# ---------------------------------------------------------------------
# Euler angle rates mapping (your original construction)
# ---------------------------------------------------------------------

ex = sp.Matrix([[1], [0], [0]])
ey = sp.Matrix([[0], [1], [0]])
ez = sp.Matrix([[0], [0], [1]])

M = sp.simplify(sp.Matrix.hstack((Ry @ Rx).T @ ez, Rx.T @ ey, ex).inv(), full=True)


# ---------------------------------------------------------------------
# Forces and torques in body frame
# ---------------------------------------------------------------------

f_in_body = (
    R_body_in_world.T @ sp.Matrix([[0], [0], [-mass * grav]])
    + sp.Matrix([[0], [0], [f_z]])
)


# ---------------------------------------------------------------------
# Nonlinear dynamics: x_dot = f(x, u)
# State ordering:
#   [p, euler, v_body, w_body]  => 12 states
# ---------------------------------------------------------------------

f = sp.Matrix.vstack(
    R_body_in_world @ v_b,                          # p_dot
    M @ w_b,                                        # euler_dot
    (1 / mass) * (f_in_body - w_b.cross(mass * v_b)),  # v_dot
    J.inv() @ (tau_b - w_b.cross(J @ w_b)),         # w_dot
)

f = sp.simplify(f, full=True)


# ---------------------------------------------------------------------
# Sensor model: two markers at ±arm on x-axis in body frame
# Output ordering: [a_world; b_world] => 6 outputs
# ---------------------------------------------------------------------

p_w = sp.Matrix([p_x, p_y, p_z])

a_b = sp.Matrix([arm, 0, 0])
b_b = sp.Matrix([-arm, 0, 0])

a_w = p_w + R_body_in_world @ a_b
b_w = p_w + R_body_in_world @ b_b

g_out = sp.simplify(sp.Matrix.vstack(a_w, b_w))


# ---------------------------------------------------------------------
# State and input symbol lists (DO NOT reuse `mass`!)
# ---------------------------------------------------------------------

state_syms = [p_x, p_y, p_z, psi, theta, phi, v_x, v_y, v_z, w_x, w_y, w_z]
input_syms = [tau_x, tau_y, tau_z, f_z]


# ---------------------------------------------------------------------
# Lambdified functions (force NumPy backend)
# ---------------------------------------------------------------------

f_num = sp.lambdify(state_syms + input_syms, f, modules="numpy")
g_num = sp.lambdify(state_syms + input_syms, g_out, modules="numpy")

A_num = sp.lambdify(state_syms + input_syms, f.jacobian(state_syms), modules="numpy")
B_num = sp.lambdify(state_syms + input_syms, f.jacobian(input_syms), modules="numpy")

C_num = sp.lambdify(state_syms + input_syms, g_out.jacobian(state_syms), modules="numpy")
D_num = sp.lambdify(state_syms + input_syms, g_out.jacobian(input_syms), modules="numpy")


# ---------------------------------------------------------------------
# Equilibrium point (keep exactly your original numeric hover thrust)
# ---------------------------------------------------------------------

m_e = [0.0] * 12
n_e = [0.0, 0.0, 0.0, 4.905]  # <-- keep this as pure floats to avoid SymPy leakage

# Uncomment to verify equilibrium (will be near-zero; exact zero depends on simplification)
# assert(np.allclose(np.asarray(f_num(*(m_e + n_e)), dtype=float).reshape(-1), 0.0))

A = np.asarray(A_num(*(m_e + n_e)), dtype=float)
B = np.asarray(B_num(*(m_e + n_e)), dtype=float)
C = np.asarray(C_num(*(m_e + n_e)), dtype=float)
D = np.asarray(D_num(*(m_e + n_e)), dtype=float)

o_e = np.asarray(g_num(*(m_e + n_e)), dtype=float).reshape(-1)

m_e = np.asarray(m_e, dtype=float)
n_e = np.asarray(n_e, dtype=float)


# ---------------------------------------------------------------------
# LQR
# ---------------------------------------------------------------------

def lqr(A_mat: np.ndarray, B_mat: np.ndarray, Q: np.ndarray, R: np.ndarray):
    """Solve the continuous-time LQR problem.

    Args:
        A_mat: State matrix (n x n).
        B_mat: Input matrix (n x m).
        Q: State cost (n x n), symmetric PSD.
        R: Input cost (m x m), symmetric PD.

    Returns:
        K: State feedback gain (m x n).
        P: Riccati solution (n x n).
    """
    P = linalg.solve_continuous_are(A_mat, B_mat, Q, R)
    K = np.linalg.inv(R) @ (B_mat.T @ P)
    return K, P


# ---------------------------------------------------------------------
# Controller design
# ---------------------------------------------------------------------

Q_c = np.diag([
    10.0,   # p_x
    150.0,  # p_y
    150.0,  # p_z
    50.0,   # psi
    50.0,   # theta
    50.0,   # phi
    15.0,   # v_x
    15.0,   # v_y
    15.0,   # v_z
    15.0,   # w_x
    15.0,   # w_y
    15.0,   # w_z
])

R_c = np.diag([1.0, 1.0, 1.0, 1.0]) * 1250.0

K, _ = lqr(A, B, Q_c, R_c)


# ---------------------------------------------------------------------
# Observer design (dual LQR)
# ---------------------------------------------------------------------

Q_o = np.eye(6) * 50.0

R_o = np.diag([
    10.0, 10.0, 30.0,   # p
    10.0, 10.0, 10.0,   # angles
    5.0, 5.0, 5.0,      # v
    0.1, 0.1, 0.1,      # w
])

# Use `linalg.inv` (NOT scipy.linalg.inv unless you import scipy as a module).
L_trans, _ = lqr(A.T, C.T, linalg.inv(R_o), linalg.inv(Q_o))
L = L_trans.T


class Controller(BaseController):
    """State-space drone controller with LQR tracking, observer, guidance,
    ring traversal logic, and obstacle avoidance.

    This class implements:
    - A continuous-time linear state-space model
    - LQR state feedback control
    - A Luenberger observer for state estimation
    - High-level guidance logic to pass through rings
    - Simple potential-field–based obstacle avoidance
    """

    def __init__(self):
        """Initialize system matrices, gains, references, and internal state."""

        # ------------------------------------------------------------------
        # System matrices (continuous-time linearized dynamics)
        # ------------------------------------------------------------------

        # State matrix A (12x12):
        # [positions, angles, linear velocities, angular velocities]
        self.A = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -9.81, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, -0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])

        # Input matrix B (12x4):
        # Control inputs = [tau_x, tau_y, tau_z, f_z]
        self.B = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
            [434.783, 0.0, 0.0, 0.0],
            [0.0, 434.783, 0.0, 0.0],
            [0.0, 0.0, 250.0, 0.0],
        ])

        # Output matrix C (6x12):
        # Marker-based position measurements
        self.C = np.array([
            [1.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.175, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, -0.175, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -0.175, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.175, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])

        # ------------------------------------------------------------------
        # Control and observer gains
        # ------------------------------------------------------------------

        # LQR feedback gain matrix
        self.K = np.array([
            [0.0, -0.346, -0.0, 0.0, -0.0, 0.823, -0.0, -0.265, -0.0, 0.126, 0.0, 0.0],
            [0.089, 0.0, -0.0, -0.0, 0.636, -0.0, 0.154, 0.0, 0.0, 0.0, 0.122, 0.0],
            [0.0, 0.0, -0.0, 0.2, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.117],
            [-0.0, 0.0, 0.346, 0.0, -0.0, -0.0, -0.0, 0.0, 0.599, -0.0, 0.0, 0.0],
        ])

        # Observer (Luenberger) gain matrix
        self.L = np.array([
            [4.935, -0.0, -1.148, 4.935, -0.0, 1.148],
            [-0.0, 5.904, 0.0, -0.0, 5.904, 0.0],
            [-0.0, -0.0, 1.752, -0.0, 0.0, 1.752],
            [0.0, 9.636, -0.0, 0.0, -9.636, -0.0],
            [6.558, -0.0, -5.826, 6.558, 0.0, 5.826],
            [0.0, -10.335, 0.0, 0.0, -10.335, 0.0],
            [23.171, -0.0, -12.1, 23.171, 0.0, 12.1],
            [-0.0, 32.358, -0.0, -0.0, 32.358, -0.0],
            [-0.0, -0.0, 2.236, -0.0, 0.0, 2.236],
            [0.0, -15.811, 0.0, 0.0, -15.811, 0.0],
            [8.957, 0.0, -13.03, 8.957, 0.0, 13.03],
            [0.0, 15.811, -0.0, 0.0, -15.811, -0.0],
        ])

        # ------------------------------------------------------------------
        # Equilibrium points and offsets
        # ------------------------------------------------------------------

        # Equilibrium state (hover)
        self.m_e = np.zeros(12)

        # Equilibrium input (gravity compensation)
        self.n_e = np.array([0.0, 0.0, 0.0, 4.905])

        # Marker offset relative to drone center
        self.o_e = np.array([0.175, 0.0, 0.0, -0.175, 0.0, 0.0])

        # ------------------------------------------------------------------
        # Timing and guidance parameters
        # ------------------------------------------------------------------

        # Control loop timestep
        self.dt = 0.04

        # Reference position and progression along ring normal
        self.p_ref = np.zeros(3)
        self.s_ref = 0.0
        self.s_step = 0.02
        self.s_tol = 0.01

        # Distances used for approach and traversal
        self.d_front = -0.7
        self.d_ring = 1.0
        self.clearance = 0.4

        # Optional scalar reference
        self.r = 0.0

        # ------------------------------------------------------------------
        # Limits and physical parameters
        # ------------------------------------------------------------------

        self.fz_min = 0.0
        self.fz_max = 12.0
        self.tau_max = 1.2
        self.mass = 0.25

        # ------------------------------------------------------------------
        # Estimator, controller, and internal state
        # ------------------------------------------------------------------

        # Estimated state vector
        self.xhat = self.m_e.copy().reshape(12, 1)

        # Previous control input
        self.u_prev = self.n_e.copy()

        # Desired state vector
        self.xdes = np.zeros((12, 1))

        # Current control input
        self.u = np.zeros((4, 1))

        # Measurement vector
        self.y = np.zeros((6, 1))

        # Guidance state flags
        self._initialized_s = False
        self._prev_pos_ring = None
        self.stage = 0

        # Logged variables
        self.variables_to_log = ["xhat", "u", "y", "xdes"]

        # ------------------------------------------------------------------
        # Geometry for rings and obstacle avoidance
        # ------------------------------------------------------------------

        self.r_ring = 1.0     # Ring radius
        self.r_drone = 0.15   # Drone radius
        self.d_repel = 0.3    # Repulsion distance threshold

        # Verify controllability and observability
        self.check_ability()

    def check_ability(self):
        """Check controllability and observability of the linear system."""
        Wc = [
            np.column_stack(
                [np.linalg.matrix_power(self.A, i) @ self.B
                 for i in range(0, self.A.shape[0])]
            )
        ]
        assert np.linalg.matrix_rank(Wc) == self.A.shape[0]

        Wo = self.C
        for i in range(1, self.A.shape[0]):
            Wo = np.vstack([Wo, self.C @ np.linalg.matrix_power(self.A, i)])
        assert np.linalg.matrix_rank(Wo) == self.A.shape[0]

    def get_color(self) -> list[float]:
        """Return visualization color for the drone."""
        return [1.0, 0.373, 0.02]

    def reset(self) -> None:
        """Reset estimator, controller state, and guidance logic."""
        # Initialize state estimate
        self.xhat = self.m_e.copy().reshape(12, 1)

        # Reset controller variables
        self.xdes = np.zeros((12, 1))
        self.u = np.zeros((4, 1))
        self.y = np.zeros((6, 1))

        # Reset guidance logic
        self.s_ref = 0.0
        self._initialized_s = False
        self._prev_pos_ring = None
        self.stage = 0

        # Initialize reference position
        self.p_ref = self.m_e[0:3].copy()
        self.r = float(self.p_ref[0])

        # Store last altitude
        self.last_z = float(self.p_ref[2])

        # Reset previous input
        self.u_prev = self.n_e.copy()

    def compute(
        self,
        observation: ControlObservation,
    )  -> tuple[DroneCommand, DroneControllerStep]:
        """Run one control step.

        Args:
            observation: Current control observation including marker measurements,
                mission target, and simulator state.

        Returns:
            Tuple of control inputs (tau_x, tau_y, tau_z, f_z).
        """
        pos_markers = observation.pos_markers
        pos_target = observation.pos_target
        dir_target = observation.dir_target

        # --- Measurement update ---
        y = pos_markers - self.o_e
        self.y = y.reshape(6, 1)

        # --- Drone center estimation ---
        a = pos_markers[0:3]
        b = pos_markers[3:6]
        p_center = 0.5 * (a + b)
        p_hat = self.xhat[0:3, 0]

        if dir_target is None:
            # Hover/stability missions should track the target position directly.
            p_ref_raw = np.asarray(pos_target, dtype=float)
            self._initialized_s = False
            self._prev_pos_ring = None
            self.stage = 0
        else:
            # --- Ring switching detection ---
            if self._prev_pos_ring is None:
                self._prev_pos_ring = pos_target.copy()
            else:
                if np.linalg.norm(pos_target - self._prev_pos_ring) > 0.2:
                    self.s_ref = 0.0
                    self._initialized_s = False
                    self.stage = 0
                    self._prev_pos_ring = pos_target.copy()

            # --- Ring geometry ---
            n_hat = dir_target / np.linalg.norm(dir_target)
            q = pos_target

            # --- Initialize progression along ring normal ---
            if not self._initialized_s:
                rel = p_center - pos_target
                self.s_ref = float(rel @ n_hat)
                self._initialized_s = True

            # --- Two-stage progression logic ---
            s_target = self.d_front if self.stage == 0 else self.d_ring
            s_error = s_target - self.s_ref

            if abs(s_error) > self.s_tol:
                step = np.sign(s_error) * min(self.s_step, abs(s_error))
                self.s_ref += step
            else:
                if self.stage == 0:
                    self.stage = 1

            # --- Raw reference position ---
            p_ref_raw = pos_target + self.s_ref * n_hat

            # --- Obstacle and ring avoidance ---
            grad_avoid = np.zeros(3)
            eps = 1e-6

            # Ring avoidance
            rel = p_center - q
            s_along = np.dot(rel, n_hat)
            if s_along < 0.1:
                v_n = s_along * n_hat
                v_t = rel - v_n
                vt_norm = np.linalg.norm(v_t) + eps
                pobst = q + self.r_ring * v_t / vt_norm
                r = p_center - pobst
                rn = np.linalg.norm(r) + eps
                d = rn - self.r_drone
                if d < self.d_repel:
                    grad_avoid += -self.d_repel * r / ((d**2 + eps) * rn)

            # Other agent avoidance
            # for dog in pos_others:
            #     r = p_center - np.array(dog)
            #     rn = np.linalg.norm(r) + eps
            #     d = rn - self.r_drone
            #     if d < self.d_repel:
            #         grad_avoid += -self.d_repel * r / ((d**2 + eps) * rn)

            # Apply avoidance correction
            p_ref_raw = p_ref_raw + grad_avoid

            # --- Exit and clearance logic ---
            if self.stage == 1:
                dist_along_axis = float((p_center - pos_target) @ n_hat)
                required_clearance = self.r_ring + 0.6
                if dist_along_axis < required_clearance:
                    self.s_ref += self.s_step
                    p_ref_raw = pos_target + self.s_ref * n_hat + grad_avoid
                else:
                    self.stage = 0
                    self._initialized_s = False

        # --- Limit reference step size ---
        max_step_xy = 0.125
        max_step_z = 0.125
        delta = p_ref_raw - self.p_ref

        delta_xy = delta.copy()
        delta_xy[2] = 0.0
        dist_xy = np.linalg.norm(delta_xy)
        if dist_xy > max_step_xy:
            delta_xy *= max_step_xy / dist_xy

        delta_z = np.clip(delta[2], -max_step_z, max_step_z)

        self.p_ref = self.p_ref + np.array(
            [delta_xy[0], delta_xy[1], delta_z]
        )
        p_ref = self.p_ref

        # --- LQR tracking ---
        self.xdes = np.zeros((12, 1))
        self.xdes[0, 0] = p_ref[0]
        self.xdes[1, 0] = p_ref[1]
        self.xdes[2, 0] = p_ref[2]

        u = self.n_e.reshape(4, 1) - self.K @ (self.xhat - self.xdes)
        self.u = u

        # --- Observer update ---
        y_hat = self.C @ self.xhat
        xdot_hat = (
            self.A @ self.xhat
            + self.B @ (-self.K @ (self.xhat - self.xdes))
            + self.L @ (self.y - y_hat)
        )
        self.xhat = self.xhat + self.dt * xdot_hat

        # --- Return control commands ---
        tau_x = float(u[0, 0])
        tau_y = float(u[1, 0])
        tau_z = float(u[2, 0])
        f_z = float(u[3, 0])

        data = self.dump_data(
            torque_cmd=np.array([tau_x,tau_y,tau_z]),
            force_cmd=f_z
        )

        return DroneCommand(tau_x, tau_y, tau_z, f_z), data

    def get_log_keys(self) -> list[str]:
        return self.variables_to_log

    def dump_data(self, torque_cmd: np.ndarray, force_cmd: float) -> DroneControllerStep:
        var_to_log = {}
        for var in self.variables_to_log:
            var_to_log[var] = getattr(self, var)
        
        data = DroneControllerStep(
            torque_commands=torque_cmd, 
            force_command=force_cmd,
            controller_specific_data=var_to_log
            )
        
        return data
