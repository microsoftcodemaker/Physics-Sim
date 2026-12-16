"""Entry point: python -m physics_sim [scene.json]"""

import sys


def main() -> None:
    from physics_sim.app import run

    sys.exit(run())


if __name__ == "__main__":
    main()
