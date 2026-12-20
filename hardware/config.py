"""Settings for the IBM pilot. Edit only this file."""

# Name you gave the saved account in step0 (the API key itself is never stored in any script).
ACCOUNT_NAME = "qmlp"

# QPU to use. None = least busy operational QPU with at least 14 qubits, chosen in step 1.
# Open Plan QPUs include e.g. "ibm_kingston", "ibm_fez", "ibm_marrakesh", "ibm_torino".
BACKEND = None

# Total QPU time (seconds) that ALL jobs of this pilot may use together. The Open Plan gives 600 s per 28 days;
# 540 s keeps one minute in reserve. Only QPU time counts: transpiling on your computer and waiting in the queue do not.
BUDGET_SECONDS = 540

# Factor applied to every QPU-time estimate before a job is allowed to start (protects the budget).
SAFETY = 1.3

# ---------------- H2 job (20 bond lengths, 0.5-2.0 A; 9 measurement settings each)
H2_SHOTS_PER_GEOMETRY = 8000      # shared among the 9 settings as in the Letter (proportional to sum |c_P|)
H2_MIN_SHOTS_PER_SETTING = 200    # floor, so every setting (also the four XXYY settings) is measured
CAL_SHOTS = 8000                  # readout calibration (all-0 and all-1), per circuit

# ---------------- H2O jobs (RHF determinant in the Lowdin basis; 655 settings per geometry; one job per geometry)
# Bond-breaking scan of one O-H bond: UHF determinant, r2 = 0.989 A and theta = 100.0 deg fixed.
# Geometries are run in this order while the budget lasts; the number is the largest number of shots for that job.
WATER_PLAN = [("r1_0.99", 200000), ("r1_1.50", 200000), ("r1_2.00", 200000), ("r1_2.50", 200000),
              ("r1_1.20", 200000), ("r1_0.85", 200000)]
WATER_MIN_SHOTS_PER_GEOMETRY = 100000   # below this a water job is not worth running and is skipped
WATER_MIN_SHOTS_PER_SETTING = 40

# Dynamical decoupling during idle periods (no extra shots, usually reduces errors).
DYNAMICAL_DECOUPLING = True

# Rehearsal only (--local): all shot numbers are multiplied by this factor so the noisy simulation runs quickly.
LOCAL_SHOT_SCALE = 0.05
