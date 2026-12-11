/** Versioned shift handover. The dashboard and Node CLI read the same records. */
export const BLACK_BOX_STATUS = Object.freeze({
  implemented: true,
  schemaVersion: 1,
  message: 'ATLAS-6R Cell 04 shift handover',
});

const entries = [
  {
    id: 'motion-limits',
    status: 'verified',
    topic: 'Speed and dispatch time',
    finding: 'Speed scale is inclusive from 0.05 to 1.0. Each move contributes 0.15 s of dispatch and settling time in addition to the joint move duration. The candidate runs at 0.8.',
    sources: [
      'packages/robot-model/index.js (ROBOT_MODEL.timing and computeJointMoveDuration)',
      'packages/simulation-engine/index.js (moveJoints)',
      'candidate/controller/missionController.js (MOVE_SPEED_SCALE)',
    ],
  },
  {
    id: 'speed-cap-claim',
    status: 'contradicted',
    topic: 'REC-02 and Shift Beta reported a controller speed cap of 0.80',
    finding: 'The recorded probe rejected 1.2 and its error message lists the accepted range [0.05, 1]. The engine accepts 1.0. A scale of 0.8 is a candidate choice.',
    sources: [
      'assessment/level-02/shift-records/02_experiment_speed_cap.json (REC-02)',
      'assessment/level-02/shift-records/05_shift_beta_contradiction.md',
      'packages/robot-model/index.js (timing.maxSpeedScale)',
      'packages/simulation-engine/index.js (moveJoints range check)',
    ],
  },
  {
    id: 'payload-and-gripper',
    status: 'verified',
    topic: 'TCP offset, swept payload, grasp and safe release',
    finding: 'The wrist-to-TCP offset is 0.14 m and EM-01 is 70 × 70 × 80 mm. The rigid grasp offset and rotation affect the swept payload geometry. Grasp requires downward alignment, at most 32 mm XY error and 28 mm Z error. The maximum release drop is 45 mm above the supported resting position of the module centre. The candidate aims for a 3 mm drop.',
    sources: [
      'assessment/level-02/shift-records/01_shift_alpha_log.md',
      'packages/robot-model/index.js (dimensions and gripper)',
      'packages/collision-engine/index.js (buildCarriedObjectOBB and checkSweptPath)',
      'packages/simulation-engine/index.js (closeGripper and openGripper)',
      'candidate/controller/missionController.js (RELEASE_CLEARANCE and place)',
    ],
  },
  {
    id: 'partition-change',
    status: 'outdated',
    topic: 'Shift Alpha recommended a fixed 0.36 m crossing height',
    finding: 'MC-412 records the partition upgrade from 0.28 to 0.42 m. The public soak case uses the 0.42 m baffle. In efficiency_corridor the lower baffle is 0.28 m and the overhead duct spans 0.62–0.74 m in Z. Read the active obstacle geometry and verify a full swept path for every crossing.',
    sources: [
      'assessment/level-02/shift-records/01_shift_alpha_log.md',
      'assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412)',
      'scenarios/public/soak_test_fault.json (baffle_upgraded)',
      'scenarios/public/efficiency_corridor.json (lower_baffle and overhead_duct)',
    ],
  },
  {
    id: 'station-and-noise',
    status: 'verified',
    topic: 'Shifted destination and bounded perception error',
    finding: 'MC-412 reports Station B moved 40 mm along +Y and describes a 12 mm field upper bound. The public soak_test_fault fixture uses a 10 mm XY sensing radius, at most 2.5 mm absolute Z error and one injected slip. The per-object sensing offset is fixed for a given reset seed and applies only while the module is unheld.',
    sources: [
      'assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412)',
      'scenarios/public/baseline.json and scenarios/public/soak_test_fault.json (destination and sensorNoise)',
      'packages/simulation-engine/index.js (reset and getObjectPose)',
    ],
  },
  {
    id: 'gripper-diagnosis',
    status: 'contradicted',
    topic: 'Shift Beta attributed the failed close to IK or grasp range',
    finding: 'REC-06 shows a successful approach, GRIPPER_SLIP_FAULT on attempt one, a successful empty-jaw open and a successful second close with 9.4 mm XY error. The simulator checks alignment and capture range before injecting the slip. The candidate now inspects the failed grasp, opens, rereads the measured pose and retries.',
    sources: [
      'assessment/level-02/shift-records/05_shift_beta_contradiction.md',
      'assessment/level-02/shift-records/06_raw_fault_trace.json (REC-06, events 4–7)',
      'packages/simulation-engine/index.js (closeGripper fault branch)',
      'candidate/controller/missionController.js (grasp)',
    ],
  },
  {
    id: 'ik-seed',
    status: 'verified',
    topic: 'IK branch continuity and the two seed defaults',
    finding: 'The raw kinematics solver defaults to home and ranks solutions by joint-space distance to the supplied seed. The public tools wrapper defaults to the live joints, which can differ from a hypothetical waypoint. Pass an explicit seed for planning, keep valid branches available and sweep-check the selected motion. REC-03 records a historical benefit from seeding waypoint transitions.',
    sources: [
      'assessment/level-02/shift-records/03_experiment_ik_flip.md (REC-03)',
      'packages/kinematics/index.js (solveIK)',
      'packages/robot-tools/index.js (solveIK wrapper)',
      'candidate/strategies/planRoute.js (waypointJoints and planRoute)',
    ],
  },
  {
    id: 'open-items',
    status: 'follow-up',
    topic: 'REC-07 and next shift actions',
    finding: 'Slip recovery is implemented. The controller uses the measured XY during noisy pickup and compensates the measured held offset during placement. Keep Station B and the obstacles scene-driven. Recheck combined raised obstacles, shifted stations, noise and slip on unseen layouts. Compare any route or speed change to the saved Level 1 six-scenario baseline.',
    sources: [
      'assessment/level-02/shift-records/07_open_questions.md (REC-07)',
      'candidate/controller/missionController.js (grasp and place)',
      'candidate/strategies/planRoute.js (sceneWaypoints and shortenRoute)',
      'candidate/experiments/baseline_metrics.json',
    ],
  },
];

export async function listEntries() {
  return { ok: true, entries: structuredClone(entries) };
}

/** Filter by a simple text phrase and/or an exact status. */
export async function queryEntries({ text = '', status } = {}) {
  const phrase = text.trim().toLowerCase();
  const matches = entries.filter((entry) =>
    (!status || entry.status === status) && JSON.stringify(entry).toLowerCase().includes(phrase),
  );
  return { ok: true, entries: structuredClone(matches) };
}

export async function exportHandover() {
  const { entries: records } = await listEntries();
  return {
    ok: true,
    schemaVersion: BLACK_BOX_STATUS.schemaVersion,
    workcell: 'ATLAS-6R Cell 04',
    summary: 'JavaScript pick-and-place controller with swept payload checks, measured grasp-offset compensation and a verified gripper-slip retry. Preserve the captured Level 1 benchmark and validate every optimization on six scenarios.',
    records,
  };
}
