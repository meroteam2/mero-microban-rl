import csv
from pathlib import Path

from mero import term
from mero.controller import IDLE, STAND, WALK
from mero.cpg_walk import CpgWalk
from mero.sim.harness import SimRobot
from mero.walklog import WalkLog


PROFILE = Path(__file__).resolve().parents[1] / "models" / "cpg_slow.json"


def test_cpg_walk_and_stop(tmp_path):
    gait = CpgWalk(PROFILE)
    robot = SimRobot(cpg=gait, vin=5.0, act_delay_s=.017)
    robot.ctl.log = WalkLog(tmp_path)
    robot.stand_up()
    robot.key(term.KEY_SPACE)
    robot.tick(18)
    assert robot.ctl.state == WALK
    assert gait.motion_ticks == 0
    start = robot.plant.trunk_pos[0]
    robot.key(term.KEY_UP)
    swung = set()
    for _ in range(270):
        robot.tick()
        swung.add(gait.swing_side)
        assert robot.ctl.state == WALK, robot.events
    assert {"left", "right"} <= swung
    assert robot.plant.trunk_pos[0] - start > .1
    robot.key(term.KEY_SPACE)
    assert robot.run_until(lambda: robot.ctl.state == STAND, 3.)
    with next(tmp_path.glob("*.csv")).open(encoding="utf-8", newline="") as log_file:
        rows = list(csv.DictReader(log_file))
    assert {"left", "right"} <= {row["cpg_swing_leg"] for row in rows}
    assert all(row.get(None) is None for row in rows)
    assert any(float(row["kp_left_knee"]) > 175 and row["goal_write_ms"] for row in rows if row["cpg_phase_tick"])
    assert any(row["gain_write_ms"] for row in rows)
    robot.key("k")
    assert not any(robot.bus.read_torque_enabled().values())


def test_cpg_refuses_torque_with_out_of_range_motor_voltage():
    robot = SimRobot(cpg=CpgWalk(PROFILE), vin=8.2)
    robot.tick(3)
    robot.key("t")
    assert robot.ctl.state == IDLE
    assert not any(robot.bus.read_torque_enabled().values())
