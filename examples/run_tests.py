"""Load the test suite and run it, as the continuous-integration job does."""

import sys
import unittest


def main() -> int:
    """Load ``tests`` and run every test.

    :return: 0 if all tests passed, 1 otherwise.
    """
    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
