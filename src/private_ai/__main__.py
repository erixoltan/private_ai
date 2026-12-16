import sys

if sys.version_info < (3, 11):
    # Said here, in words an old Python can still read, rather than as a missing module somewhere inside.
    raise SystemExit(
        "private_ai needs Python 3.11 or later, and this is Python %d.%d (%s).\n"
        "Run it with a newer one, for example: python3.13 -m private_ai ...\n"
        "On a Mac, `ls /Library/Frameworks/Python.framework/Versions/*/bin/python3` lists those installed from python.org."
        % (sys.version_info[0], sys.version_info[1], sys.executable)
    )

from private_ai.cli import main  # noqa: E402

raise SystemExit(main())
