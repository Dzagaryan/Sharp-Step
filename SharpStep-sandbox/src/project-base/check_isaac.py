"""Verify that Isaac Sim can advance a local PhysX scene on CUDA."""

import argparse

from isaaclab.app import AppLauncher


def check_physics(device: str) -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab_physx.physics import PhysxCfg

    dt = 0.005
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device, physics=PhysxCfg()))
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        )
    )
    sim.reset()
    start_z = cube.data.root_link_pos_w.torch[0, 2].item()
    for _ in range(20):
        sim.step(render=False)
        cube.update(dt)
    end_z = cube.data.root_link_pos_w.torch[0, 2].item()
    if not 0.03 < start_z - end_z < 0.07:
        raise RuntimeError(f"Unexpected displacement after 0.1 s: {start_z - end_z:.6f} m")
    print(f"SharpStep PhysX check passed on {sim.device}: z {start_z:.4f} m -> {end_z:.4f} m", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    launcher = AppLauncher(parser.parse_args())
    try:
        check_physics(launcher.device)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
