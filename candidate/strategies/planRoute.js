import { computeJointMoveDuration, ROBOT_MODEL } from '../../packages/robot-model/index.js';

function jointDistance(a, b) {
  return Math.hypot(...a.map((angle, axis) => angle - b[axis]));
}

function collisionFree(result) {
  return result.ok && !result.data.colliding;
}

function clearSegment(tools, fromJoints, toJoints) {
  return collisionFree(tools.checkCollision({ fromJoints, toJoints }));
}

function* sceneWaypoints(env, start, end, clearance) {
  // Sample vertical approaches and the transfer corridor at useful clearances.
  const highEndpoint = Math.max(start[2], end[2]);
  const heights = new Set([highEndpoint + clearance, highEndpoint + 2 * clearance]);
  for (const obstacle of env.obstacles) {
    const height = obstacle.type === 'cylinder' ? obstacle.height : obstacle.size[2];
    heights.add(obstacle.position[2] + height / 2 + clearance);
  }
  for (const z of heights) {
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      yield [start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]), z];
    }
  }

  for (const obstacle of env.obstacles) {
    const [x, y] = obstacle.position;
    const [halfX, halfY] = obstacle.type === 'cylinder'
      ? [obstacle.radius, obstacle.radius]
      : obstacle.size.slice(0, 2).map((size) => size / 2);
    const cos = Math.cos(obstacle.yaw ?? 0);
    const sin = Math.sin(obstacle.yaw ?? 0);
    for (const z of heights) {
      for (let direction = 0; direction < 8; direction++) {
        const angle = direction * Math.PI / 4;
        const sideX = (halfX + clearance) * Math.round(Math.cos(angle));
        const sideY = (halfY + clearance) * Math.round(Math.sin(angle));
        yield [x + cos * sideX - sin * sideY, y + sin * sideX + cos * sideY, z];
      }
    }
  }
}

function* workspaceWaypoints({ xMin, xMax, yMin, yMax, zMin, zMax }, step) {
  for (let z = zMin + step / 2; z < zMax; z += step) {
    for (let x = xMin + step / 2; x < xMax; x += step) {
      for (let y = yMin + step / 2; y < yMax; y += step) {
        yield [x, y, z];
      }
    }
  }
}

function* waypointJoints(tools, positions, workspace, yaw, seedJoints) {
  const { xMin, xMax, yMin, yMax, zMin, zMax } = workspace;
  const seen = new Set();
  for (const position of positions) {
    const [x, y, z] = position;
    if (x < xMin || x > xMax || y < yMin || y > yMax || z < zMin || z > zMax) continue;
    const key = position.map((value) => value.toFixed(5)).join(',');
    if (seen.has(key)) continue;
    seen.add(key);

    const ik = tools.solveIK({ position, yaw }, { seedJoints });
    if (!ik.ok) continue;
    for (const { joints } of ik.data.allSolutions) {
      if (collisionFree(tools.checkCollision(joints))) yield joints;
    }
  }
}

function searchRoadmap(tools, start, goals, waypoints, neighborCount) {
  const nodes = [start, ...goals, ...waypoints];
  const goalEnd = 1 + goals.length;
  const estimates = nodes.map((q) => Math.min(...goals.map((goal) => jointDistance(q, goal))));
  const costs = nodes.map(() => Infinity);
  const parents = nodes.map(() => -1);
  const open = new Set([0]);
  costs[0] = 0;

  while (open.size > 0) {
    let current = -1;
    for (const index of open) {
      if (current < 0 || costs[index] + estimates[index] < costs[current] + estimates[current]) {
        current = index;
      }
    }
    open.delete(current);
    if (current > 0 && current < goalEnd) {
      const route = [];
      for (let index = current; index !== 0; index = parents[index]) route.push(nodes[index]);
      return route.reverse();
    }

    const nearest = waypoints
      .map((q, index) => ({ index: goalEnd + index, distance: jointDistance(nodes[current], q) }))
      .filter(({ index }) => index !== current)
      .sort((a, b) => a.distance - b.distance)
      .slice(0, neighborCount);
    const targets = goals.map((q, index) => ({ index: index + 1, distance: jointDistance(nodes[current], q) }));
    for (const { index, distance } of [...targets, ...nearest]) {
      const cost = costs[current] + distance;
      if (cost >= costs[index] || !clearSegment(tools, nodes[current], nodes[index])) continue;
      costs[index] = cost;
      parents[index] = current;
      open.add(index);
    }
  }
  return null;
}

// Pick the fastest subsequence of an already checked route, keeping its exact goal.
function shortenRoute(tools, start, route, speedScale) {
  const nodes = [start, ...route];
  const costs = [0];
  const parents = [-1];
  for (let end = 1; end < nodes.length; end++) {
    costs[end] = Infinity;
    for (let from = end - 1; from >= 0; from--) {
      const time = costs[from] + ROBOT_MODEL.timing.moveCommandOverhead
        + computeJointMoveDuration(nodes[from], nodes[end], speedScale);
      if (time >= costs[end]) continue;
      // The roadmap already proved the consecutive edges. Check each proposed shortcut.
      if (from !== end - 1 && !clearSegment(tools, nodes[from], nodes[end])) continue;
      costs[end] = time;
      parents[end] = from;
    }
  }

  const shortened = [];
  for (let index = nodes.length - 1; index > 0; index = parents[index]) shortened.push(nodes[index]);
  return shortened.reverse();
}

/** Plan joint-interpolated motion using the same swept checker as moveJoints. */
export function planRoute(tools, env, current, target, objectSize, speedScale) {
  const { joints: start, endEffectorPose: tcp } = current;
  const ik = tools.solveIK(target, { seedJoints: start });
  if (!ik.ok) return null;

  const goals = ik.data.allSolutions
    .map(({ joints }) => joints)
    .filter((joints) => collisionFree(tools.checkCollision(joints)));
  for (const goal of goals) {
    if (jointDistance(start, goal) < 1e-6) return [];
    if (clearSegment(tools, start, goal)) return [goal];
  }
  if (goals.length === 0) return null;

  const clearance = Math.max(...objectSize) + 0.04;
  const nearby = [...waypointJoints(
    tools, sceneWaypoints(env, tcp.position, target.position, clearance), env.workspace, target.yaw, start,
  )];
  const localRoute = searchRoadmap(tools, start, goals, nearby, 14);
  if (localRoute) return shortenRoute(tools, start, localRoute, speedScale);

  const grid = waypointJoints(tools, workspaceWaypoints(env.workspace, 1.5 * clearance), env.workspace, target.yaw, start);
  const route = searchRoadmap(tools, start, goals, [...nearby, ...grid], 20);
  return route && shortenRoute(tools, start, route, speedScale);
}
