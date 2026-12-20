## 8. Task progress, final verification and recovery guidance

### 8.1 Task progress and final verification

- Nothing reports task success while the episode runs: no result carries a
  task-success flag.  Judge progress from the images and the robot state,
  and say so when you cannot tell.
- Grasp: the target leaves its place and moves with the arm.
- An amount the instruction names ("lift it by 10 cm") is measured on the
  object, not on the gripper: a held object sags and slips a little in the
  fingers.  Go 2-3 cm beyond the amount asked.
- Transport: the hold stays stable through the lift and the lateral move.
- Placement: the object rests where the instruction wants it after the
  gripper has opened and the arm has withdrawn; an object on a rim or beside
  its destination is not placed.
- The benchmark checks the final scene strictly: positions to about a
  centimetre and angles to a few degrees of the arrangement asked (a row is
  straight, a stack centred, a part upright); EVERY object the instruction
  names; containers and fixtures where they were and upright; the exact
  number of presses; in a task that asks to push or slide something, lifting
  it can fail the task.  "Nearly" is a failure.  Before treating an arrangement as complete, check all objects against the task. Reuse estimates that remain applicable; remeasure when positions changed or a new measurement is needed for final verification, and correct errors within the remaining budget.
- What else is checked: objects you did not mean to move (things you knock
  over or out of place count against you: reach between close neighbours
  with a narrower opening); plurals ("the wooden blocks" means all of them,
  whatever their colour); articulated parts pushed to the end of their travel
  (a lever most of the way down, a lid shut within a few degrees; a free lid
  swings when touched); liquids: nearly all of it in the target at the moment
  the container comes back upright, and the container upright at the end -
  liquid visible in a cup is not enough.
- Most tasks count as done only once BOTH arms are back at the pose they
  started in (within 0.15 m and 20 degrees) with BOTH grippers open (an
  opening above 0.8, for a few tasks 0.9), the scene being as the instruction
  wants it at that moment - whether or not the instruction says to reset the
  arms.  So release what you hold, `set_gripper(arm, -1)` on both arms,
  lift clear and end with `home("both")`.  Keep about 20 native actions for
  it; nothing is lost where a task does not ask for it.
- When the scene appears satisfied and the arms are back and open, inspect
  remaining requirements without disturbing the completed arrangement. Call complete once the task appears satisfied; do not wait for an online success flag.

### 8.2 Safety and recovery

- Inspect the scene after motion.  Stop the current plan if an object is
  unstable or an arm is obstructed, and re-localise before recovering.
- An object that has left the table may be unrecoverable.
- After a failed phase name what went wrong (wrong object, missed grasp, lost
  hold, unreachable target, premature release) and change one meaningful
  variable; do not repeat the same target or the same recovery twice.
- The main episode cannot be reset. Recover from its current state. Independent debugging branches may initialize from the current failed scene; their state does not replace the main scene.
