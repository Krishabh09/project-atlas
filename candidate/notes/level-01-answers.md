# Level 1 engineering answers

## 1. Language and routing

The controller uses JavaScript in the default simulator mode, so the same entry point works in the CLI and dashboard. It reads the module, destination, and obstacle geometry from the workcell, checks direct joint sweeps first, and searches a graph of IK solutions when a direct move is blocked. The graph samples above and around obstacles and uses workspace samples when those waypoints are insufficient.

## 2. Physical limits and swept collisions

Swept collision checking mattered most. Clear endpoints can still produce a collision as the arm swings between them, so each candidate edge is checked as the same joint-space move that will be executed. The controller plans the transfer after grasping, when the collision checker includes the module and its actual offset relative to the gripper.

## 3. Gripper slip and sensor uncertainty

The soak log shows the first close returning `GRIPPER_SLIP_FAULT` with contact and an empty gripper. The controller checks the close and gripper state, opens the jaws, reads the module pose again, and retries with a bounded attempt count. It aims at the measured XY because the noise fits inside the grasp envelope, then uses the noise-free held pose to compensate for the grasp offset at Station B.

## 4. Custom scenario and verification

`custom_offset_gate` combines a rotated partition, an offset cylinder, and shifted stations at different heights. A corridor narrow enough to require waypoints between the planner's samples could still defeat the search even if a route exists. The seed-42 CLI run reported a pass, zero collisions, zero constraint violations, and zero XY and Z placement error.
