"""Run one action by hand, e.g.:

    .venv/bin/python try_action.py play_song "never gonna give you up"
    .venv/bin/python try_action.py set_volume 40
    .venv/bin/python try_action.py open_app notes
"""

import sys

from agent.actions import ACTIONS, run_action

if len(sys.argv) < 2:
    print("Actions:")
    for name, (_, desc) in ACTIONS.items():
        print(f"  {name:24} {desc}")
    sys.exit(0)

print(run_action(sys.argv[1], *sys.argv[2:]))
