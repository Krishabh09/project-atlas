import { planRoute } from '../strategies/planRoute.js';

const MAX_GRASP_ATTEMPTS = 3;
const RELEASE_CLEARANCE = 0.003;
const GRASP_RADIUS = 0.032;
const MAX_RELEASE_XY = 0.025;
const MOVE_SPEED_SCALE = 0.8;

function requireOk(result, action) {
  if (!result.ok) throw new Error(`${action} failed (${result.code}): ${result.message}`);
  return result.data;
}

function* horizontalOffsets(radius) {
  yield [0, 0];
  if (radius <= 0) return;
  for (const distance of [radius / 2, radius]) {
    for (let direction = 0; direction < 8; direction++) {
      const angle = direction * Math.PI / 4;
      yield [distance * Math.cos(angle), distance * Math.sin(angle)];
    }
  }
}

function* graspTargets(object) {
  const [x, y, z] = object.position;
  const radius = object.uncertainty.enabled ? 0 : GRASP_RADIUS - 0.002;
  for (const [dx, dy] of horizontalOffsets(radius)) {
    for (const lift of [0, 0.012, 0.022]) {
      yield { position: [x + dx, y + dy, z + lift], yaw: object.yaw };
    }
  }
}

function moveSafely(tools, env, targets, objectSize, action) {
  const current = requireOk(tools.getRobotState(), 'Read robot state');
  let route = null;
  for (const target of targets) {
    route = planRoute(tools, env, current, target, objectSize, MOVE_SPEED_SCALE);
    if (route) break;
  }
  if (!route) throw new Error(`No collision-free route found within the ${action} envelope.`);
  if (route.length === 0) return;

  const waypoints = route.map((joints) => requireOk(tools.computeFK(joints), 'Preview route').tcp.position);
  requireOk(tools.setPlannedPath([current.endEffectorPose.position, ...waypoints]), 'Draw route');
  for (const joints of route) {
    requireOk(tools.moveJoints(joints, { speedScale: MOVE_SPEED_SCALE }), 'Execute planned motion');
  }
}

function grasp(tools, env, objectId) {
  for (let attempt = 0; attempt < MAX_GRASP_ATTEMPTS; attempt++) {
    const object = requireOk(tools.getObjectPose(objectId), 'Sense unheld module');
    // The bounded XY uncertainty fits inside the capture zone. Aim at the reading.
    moveSafely(tools, env, graspTargets(object), object.size, 'grasp');

    const close = tools.closeGripper();
    const gripper = requireOk(tools.inspectGripper(), 'Inspect grasp');
    if (close.ok && close.data.holdingObjectId === objectId && gripper.holdingObjectId === objectId) return;
    if (close.code === 'GRIPPER_SLIP_FAULT' && !gripper.holdingObjectId) {
      requireOk(tools.openGripper(), 'Reset jaws after slip');
      continue;
    }
    requireOk(close, 'Close gripper');
    throw new Error(`Grasp did not secure ${objectId}.`);
  }
  throw new Error(`Gripper slip persisted for ${MAX_GRASP_ATTEMPTS} attempts.`);
}

function place(tools, env, objectId) {
  const { destination, platforms } = env;
  const held = requireOk(tools.getObjectPose(objectId), 'Sense held module');
  const tcp = requireOk(tools.getEndEffectorPose(), 'Read grasp pose');
  // For a top-down pose, its tool X axis points opposite the horizontal yaw heading.
  const rotation = tcp.orientation.rotationMatrix;
  const graspYaw = Math.atan2(-rotation[1][0], -rotation[0][0]);
  const station = platforms.find(({ id }) => id === destination.id);
  const yawChange = destination.yawTolerance == null ? 0 : (destination.yaw ?? station?.yaw ?? 0) - held.yaw;
  const [dx, dy, dz] = held.position.map((value, axis) => value - tcp.position[axis]);
  const cos = Math.cos(yawChange);
  const sin = Math.sin(yawChange);
  const restingHeight = destination.surfaceZ + held.size[2] / 2;
  const [x, y] = destination.position;
  const xyTolerance = Math.min(destination.tolerance, MAX_RELEASE_XY);
  const boxRadius = Math.hypot(held.size[0], held.size[1]) / 2;
  const supportMargin = station ? Math.min(
    station.size[0] / 2 - Math.abs(x - station.position[0]),
    station.size[1] / 2 - Math.abs(y - station.position[1]),
  ) - boxRadius : 0;
  const fallbackRadius = Math.min(xyTolerance - 0.001, supportMargin);
  const targetX = x - (cos * dx - sin * dy);
  const targetY = y - (sin * dx + cos * dy);

  function* releaseTargets() {
    for (const [shiftX, shiftY] of horizontalOffsets(fallbackRadius)) {
      yield {
        position: [targetX + shiftX, targetY + shiftY, restingHeight + RELEASE_CLEARANCE - dz],
        yaw: graspYaw + yawChange,
      };
    }
  }
  moveSafely(tools, env, releaseTargets(), held.size, 'release');

  const atDestination = requireOk(tools.getObjectPose(objectId), 'Verify module position before release');
  const xyError = Math.hypot(atDestination.position[0] - x, atDestination.position[1] - y);
  const dropHeight = atDestination.position[2] - restingHeight;
  if (!atDestination.held || xyError > xyTolerance || dropHeight < 0 || dropHeight > 0.045) {
    throw new Error('Module is outside the safe release envelope.');
  }
  const release = requireOk(tools.openGripper(), 'Release module');
  const gripper = requireOk(tools.inspectGripper(), 'Verify release');
  if (release.releasedObjectId !== objectId || gripper.state !== 'open' || gripper.holdingObjectId) {
    throw new Error(`Gripper did not release ${objectId}.`);
  }
}

export async function runMission(tools, context = {}) {
  const env = requireOk(tools.scanEnvironment(), 'Scan workcell');
  const objectId = env.destination.targetObjectId;
  let missionStatus = requireOk(tools.getMissionStatus(), 'Read mission status');
  if (!missionStatus.success) {
    const gripper = requireOk(tools.inspectGripper(), 'Read initial gripper state');
    if (gripper.holdingObjectId && gripper.holdingObjectId !== objectId) {
      throw new Error(`Gripper already holds ${gripper.holdingObjectId}.`);
    }
    if (!gripper.holdingObjectId) grasp(tools, env, objectId);
    place(tools, env, objectId);
    missionStatus = requireOk(tools.getMissionStatus(), 'Verify mission completion');
    if (!missionStatus.success) throw new Error(missionStatus.reason);
  }

  return {
    controller: 'atlas-pick-and-place',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus,
  };
}

export default runMission;
