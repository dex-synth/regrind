"""Environment diagnostics only; not a retargeting or benchmark result."""
import argparse
import json


def drake_check():
    from pydrake.solvers import ClarabelSolver, MathematicalProgram
    program = MathematicalProgram()
    x = program.NewContinuousVariables(1, "x")
    program.AddQuadraticCost((x[0] - 2) ** 2)
    program.AddBoundingBoxConstraint(0, 1, x)
    result = ClarabelSolver().Solve(program)
    assert result.is_success()
    value = float(result.GetSolution(x)[0])
    assert abs(value - 1) < 1e-5, value
    print(json.dumps({"check": "drake_clarabel_solve", "solution": value, "status": "passed"}))


def isaac_check():
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "disable_viewport_updates": True,
                         "multi_gpu": False})
    try:
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid
        world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/30)
        cube = world.scene.add(DynamicCuboid(prim_path="/World/cube", name="cube",
                              position=np.array([0., 0., 1.]), size=.05, mass=.1))
        world.reset()
        z0 = float(cube.get_world_pose()[0][2])
        for _ in range(24):
            world.step(render=False)
        z1 = float(cube.get_world_pose()[0][2])
        assert .6 < z1 < z0 - .1, (z0, z1)
        print(json.dumps({"check": "isaac_headless_physics", "initial_z_m": z0,
                          "final_z_m": z1, "steps": 24, "status": "passed"}))
    finally:
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["drake", "isaac"])
    args = parser.parse_args()
    (drake_check if args.check == "drake" else isaac_check)()
