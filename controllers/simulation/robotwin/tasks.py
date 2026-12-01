"""The 50 RoboTwin 2.0 benchmark tasks.

Usage::

    python -m controllers.simulation.robotwin.tasks            # one task per line
    python -m controllers.simulation.robotwin.tasks --check a,b  # validate names
"""

from __future__ import annotations

import argparse
import sys
from typing import Iterable, List, Optional

ALL_TASKS = (
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block",
    "handover_mic", "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad",
    "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
    "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
    "place_cans_plasticbox", "place_container_plate", "place_dual_shoes", "place_empty_cup",
    "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
    "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
    "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
)


def select_tasks(names: Optional[Iterable[str]] = None) -> List[str]:
    """Return ``names`` (all tasks when empty) after rejecting unknown ones."""
    selected = [n.strip() for n in (names or ()) if n and n.strip()]
    if not selected:
        return list(ALL_TASKS)
    unknown = [n for n in selected if n not in ALL_TASKS]
    if unknown:
        raise ValueError(f"unknown RoboTwin task(s): {', '.join(unknown)}")
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate RoboTwin task names")
    return selected


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Print RoboTwin 2.0 task names.")
    parser.add_argument("--check", default="",
                        help="Comma-separated tasks to validate and print (default: all).")
    args = parser.parse_args(argv)
    try:
        tasks = select_tasks(args.check.split(","))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("\n".join(tasks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
