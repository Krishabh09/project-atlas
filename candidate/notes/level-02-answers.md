# Level 2 engineering answers

## 1. Black Box design

The versioned JavaScript records in `candidate/black-box/store.js` are the persistent handover. Each record has a status, finding and exact references so a teammate can review the evidence. The dashboard and a fresh Node process read the same records and can export a self-contained snapshot.

## 2. Contradictions caught

REC-02 and Shift Beta called 0.80 the maximum speed, but `packages/robot-model/index.js` sets the cap to 1.0. A simulator probe accepted 1.0 and rejected 1.2. Shift Beta also blamed IK for the failed grasp, while REC-06 events 4–7 show a completed approach, an injected slip and a successful retry with 9.4 mm XY error inside the 32 mm capture radius.

## 3. Optimization hypothesis and result

The inner-rack scenario took nine move commands and two gripper actions at baseline. I tested whether skipping intermediate waypoints after rechecking the entire replacement sweep would save both movement time and the 0.15 s overhead per move. The planner now chooses the fastest verified subsequence of an existing route using the simulator's joint-duration model. The inner-rack simulated cycle fell from 7.0900 s to 5.6243 s and total commands fell from 11 to 8.

## 4. Trade-offs and continuity

The shortcut search adds planning-time collision checks and can choose a closer obstacle pass. The inner-rack validator reported minimum clearance of 0.4 mm before and 0.3 mm after, with zero collisions and limit violations. The optimization keeps the same speed scale, grasp and release targets, and swept collision checker. Two fresh Node processes produced identical handovers that contained the workcell limits, corrected fault diagnosis, workcell changes and next actions.

## Before and after

The Level 1 baseline was saved before editing the controller using two runs per scenario, seeds 100 and 101. The same seeds were used for the comparison. All 12 runs passed in each benchmark with zero collisions and zero violations.

| Metric | Level 1 baseline | Level 2 optimized |
|---|---:|---:|
| Mean simulated cycle time | 4.5478 s | 4.3035 s |
| Mean total joint movement | 8.5714 rad | 8.5126 rad |
| Mean TCP path length | 1.6260 m | 1.6248 m |
| Mean command count | 6.50 | 6.00 |
| Inner-rack simulated cycle time | 7.0900 s | 5.6243 s |
| Inner-rack total commands | 11 | 8 |

The other five scenarios kept their prior benchmark metrics. The 5.37% aggregate cycle-time improvement comes from reducing the inner-rack route. The separate Level 2 validator uses seed 77 for the soak scenario and reports a 5.35% cycle-time improvement against the saved baseline.

The minimum clearance above is a simulator measurement. The extra regression sweep also passed 48 shifted layouts, 64 public soak seeds, and 12 custom runs combining shifted stations and obstacles with sensor noise and a first-attempt grip slip.

```bash
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline
npm run validate -- --level 2
```
