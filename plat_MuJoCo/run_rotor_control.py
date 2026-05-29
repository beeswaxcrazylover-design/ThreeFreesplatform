from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_XML = THIS_DIR / "plat_mujoco.xml"
ROTOR_JOINTS = ("rotor_joint1", "rotor_joint2", "rotor_joint3")
ROTOR_ACTUATORS = ("rotor1_position", "rotor2_position", "rotor3_position")
PASSIVE_JOINTS = ("up_joint1", "plat_joint", "up_joint2", "up_joint3")
CLOSURE_SITE_PAIRS = (("plat_up2_joint", "up2_end"), ("plat_up3_joint", "up3_end"))
ROTOR_LIMIT_DEG = 30.0


class ControlState:
    def __init__(self) -> None:
        self.targets = np.zeros(3, dtype=float)
        self.paused = False
        self.reset = False
        self.running = True


def make_slider_panel(state: ControlState, limit_deg: float):
    try:
        import tkinter as tk
    except Exception:
        return None

    root = tk.Tk()
    root.title("Rotor Joint Control")
    root.geometry("360x240")
    root.protocol("WM_DELETE_WINDOW", lambda: setattr(state, "running", False))

    scales = []

    def set_target(index: int, value: str) -> None:
        target_deg = max(-ROTOR_LIMIT_DEG, min(ROTOR_LIMIT_DEG, float(value)))
        state.targets[index] = math.radians(target_deg)

    for i, joint_name in enumerate(ROTOR_JOINTS):
        label = tk.Label(root, text=f"{joint_name} (deg)")
        label.pack(anchor="w", padx=12, pady=(10 if i == 0 else 6, 0))
        scale = tk.Scale(
            root,
            from_=-limit_deg,
            to=limit_deg,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            length=320,
            command=lambda value, idx=i: set_target(idx, value),
        )
        scale.set(0.0)
        scale.pack(padx=12)
        scales.append(scale)

    def reset_all() -> None:
        for scale in scales:
            scale.set(0.0)
        state.targets[:] = 0.0
        state.reset = True

    button_row = tk.Frame(root)
    button_row.pack(fill="x", padx=12, pady=12)
    tk.Button(button_row, text="Reset", command=reset_all).pack(side="left")
    tk.Button(button_row, text="Pause/Resume", command=lambda: setattr(state, "paused", not state.paused)).pack(
        side="left", padx=8
    )

    return root


def key_callback(keycode: int, state: ControlState, step: float, _limit: float) -> None:
    key = chr(keycode).lower() if 0 <= keycode < 256 else ""
    increase = {"1": 0, "2": 1, "3": 2}
    decrease = {"q": 0, "w": 1, "e": 2}
    if key in increase:
        idx = increase[key]
        state.targets[idx] = np.clip(state.targets[idx] + step, -_limit, _limit)
    elif key in decrease:
        idx = decrease[key]
        state.targets[idx] = np.clip(state.targets[idx] - step, -_limit, _limit)
    elif key == "0":
        state.targets[:] = 0.0
        state.reset = True
    elif key == " ":
        state.paused = not state.paused


def configure_camera(viewer: mujoco.viewer.Handle, model: mujoco.MjModel) -> None:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = model.stat.center
    viewer.cam.distance = max(0.35, 2.4 * float(model.stat.extent))
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25


def apply_targets(model: mujoco.MjModel, data: mujoco.MjData, actuator_ids: list[int], targets: np.ndarray) -> None:
    targets = np.clip(targets, -math.radians(ROTOR_LIMIT_DEG), math.radians(ROTOR_LIMIT_DEG))
    if all(actuator_id >= 0 for actuator_id in actuator_ids):
        data.ctrl[actuator_ids] = targets
        return

    # Fallback for XML files without actuators: write hinge positions directly.
    for joint_name, target in zip(ROTOR_JOINTS, targets):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id >= 0:
            data.qpos[model.jnt_qposadr[joint_id]] = target
            data.qvel[model.jnt_dofadr[joint_id]] = 0.0


def ids_by_name(model: mujoco.MjModel, obj_type: mujoco.mjtObj, names: tuple[str, ...]) -> list[int]:
    return [mujoco.mj_name2id(model, obj_type, name) for name in names]


def qpos_addresses(model: mujoco.MjModel, joint_ids: list[int]) -> list[int]:
    return [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]


def solve_kinematic_closure(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rotor_qposadr: list[int],
    passive_qposadr: list[int],
    site_pairs: list[tuple[int, int]],
    targets: np.ndarray,
) -> None:
    targets = np.clip(targets, -math.radians(ROTOR_LIMIT_DEG), math.radians(ROTOR_LIMIT_DEG))
    previous_passive = data.qpos[passive_qposadr].copy()

    for qposadr, target in zip(rotor_qposadr, targets):
        data.qpos[qposadr] = target

    def residual(passive_values: np.ndarray) -> np.ndarray:
        data.qpos[passive_qposadr] = passive_values
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        closure = []
        for site1, site2 in site_pairs:
            closure.extend(1000.0 * (data.site_xpos[site1] - data.site_xpos[site2]))
        regularization = 0.001 * (passive_values - previous_passive)
        return np.concatenate([np.asarray(closure), regularization])

    result = least_squares(
        residual,
        previous_passive,
        max_nfev=100,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )
    data.qpos[passive_qposadr] = result.x
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run(xml_path: Path, limit_deg: float, speed: float, dynamic: bool) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path.resolve()))
    data = mujoco.MjData(model)
    state = ControlState()
    limit_deg = min(limit_deg, ROTOR_LIMIT_DEG)
    limit = math.radians(limit_deg)
    step = math.radians(1.0)
    actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ROTOR_ACTUATORS]
    rotor_ids = ids_by_name(model, mujoco.mjtObj.mjOBJ_JOINT, ROTOR_JOINTS)
    passive_ids = ids_by_name(model, mujoco.mjtObj.mjOBJ_JOINT, PASSIVE_JOINTS)
    site_pairs = [
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site1),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site2),
        )
        for site1, site2 in CLOSURE_SITE_PAIRS
    ]
    rotor_qposadr = qpos_addresses(model, rotor_ids)
    passive_qposadr = qpos_addresses(model, passive_ids)
    model.opt.gravity[:] = [0, 0, -9.81]

    panel = make_slider_panel(state, limit_deg)

    print(f"Loaded: {xml_path.resolve()}")
    print("Slider panel: drag rotor_joint1/2/3 in degrees.")
    print("Keyboard fallback: 1/2/3 increase, Q/W/E decrease, 0 reset, Space pause.")
    print("Mouse in viewer: left drag rotate, right drag pan, wheel zoom.")
    print("Mode:", "dynamic MuJoCo stepping" if dynamic else "kinematic closed-loop rendering")

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=lambda keycode: key_callback(keycode, state, step, limit),
    ) as viewer:
        configure_camera(viewer, model)
        solve_kinematic_closure(model, data, rotor_qposadr, passive_qposadr, site_pairs, state.targets)
        viewer.sync()
        last = time.perf_counter()

        while viewer.is_running() and state.running:
            now = time.perf_counter()
            dt = now - last
            last = now

            if panel is not None:
                try:
                    panel.update_idletasks()
                    panel.update()
                except Exception:
                    state.running = False

            if state.reset:
                mujoco.mj_resetData(model, data)
                solve_kinematic_closure(model, data, rotor_qposadr, passive_qposadr, site_pairs, state.targets)
                state.reset = False

            if not state.paused:
                if dynamic:
                    apply_targets(model, data, actuator_ids, state.targets)
                    mujoco.mj_step(model, data)
                else:
                    solve_kinematic_closure(model, data, rotor_qposadr, passive_qposadr, site_pairs, state.targets)
            else:
                mujoco.mj_forward(model, data)

            viewer.sync()
            target_dt = model.opt.timestep / max(speed, 1e-6)
            time.sleep(min(max(target_dt - dt, 0.0), 0.02))

    if panel is not None:
        try:
            panel.destroy()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render and control the converted MuJoCo platform model.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo XML model path.")
    parser.add_argument("--limit-deg", type=float, default=ROTOR_LIMIT_DEG, help="Visible UI slider span in degrees.")
    parser.add_argument("--speed", type=float, default=1.0, help="Realtime speed multiplier.")
    parser.add_argument("--dynamic", action="store_true", help="Use MuJoCo dynamics instead of kinematic closure rendering.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.xml, args.limit_deg, args.speed, args.dynamic)


if __name__ == "__main__":
    main()
