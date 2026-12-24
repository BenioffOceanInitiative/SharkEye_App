"""The main window's screens (audit Part B, refactor step 8).

Each screen is its own class with a small API; ``MainWindow`` (``sharkeye_app.py``) is
the shell that builds them, wires their signals to each other and to the services,
and owns the stacked widget and the banner:

* ``home.HomePage``: the video queue and the run inputs (drone, altitude, location).
* ``processing.ProcessingController`` + ``ProgressDialog``: one batch run (worker
  threads, post-processing pool, progress, cancel).
* ``review.ReviewPage``: the detection tables, playback/overlays/frame editor and the
  experiment history.

A page keeps a reference to the window (``self.win``) for what it shares with the
others; it never reaches into another page's widgets except through ``self.win``.
"""
