# PEGS simulated robot

The fixed-base Franka Panda arm has a parallel gripper. Positions are in metres in one frame with the origin at the robot base plate, x forward toward the table, y left, and z up. The task card supplies the table height, initial grasp point and episode budget. The grasp point is the midpoint between the finger pads. Angles are in degrees. Pitch 90 points down. When pointing down, yaw 0 closes the fingers along y and yaw 90 along x. Roll turns about the approach direction.

The `agentview` camera is fixed in front of the scene. The `wrist` camera is mounted obliquely on the gripper. Both provide 640 × 480 RGB images and metric depth. Pixel coordinates are in column, row order. Camera calibration is expressed in the robot base frame. Robot observations include the measured end-effector pose and gripper opening.

The Python tool runs a cell with `robot`, `np`, and `math` available. Variables persist within the episode. The robot methods are:

- `robot.look(cams='all', grid=False, marks=None, crop=None, zoom=None, tile=False)` attaches camera images. `robot.image(cam)`, `robot.depth(cam)`, and `robot.camera(cam)` return arrays and calibration.
- `robot.to_world(cam, (column, row), z=None, pair=None)` maps a pixel to a surface point from depth. An optional z selects an intersection with that plane. An optional second camera and pixel triangulate the point. `robot.to_pixel(xyz, cam)` projects a point to a camera.
- `robot.state()` reads pose and gripper state. `robot.task` includes the task and remaining action budget.
- `robot.goto(xyz, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False)` moves to a Cartesian target or by a relative offset. The motion speed is capped at 0.05 m/s. A dry run checks workspace bounds.
- `robot.arc(center, angle, axis='z', grip=None, speed=None, dry_run=False)` executes a Cartesian arc. `robot.gripper(opening)` accepts `open`, `close`, or a fraction from 0 to 1. `robot.home()` goes to the initial pose. `robot.wait(n)` advances the simulation by n control steps.

Actions return their measured outcomes. Each control step advances simulation by 0.02 seconds. The evaluator determines completion independently and stops the episode at the action budget or a verified success.
