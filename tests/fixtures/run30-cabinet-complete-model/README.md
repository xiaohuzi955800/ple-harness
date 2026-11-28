# run30-cabinet-complete-model — TEST-ONLY fixture

Rack-complete model (every cabinet fully covered by tray + busway)
built from the run29 frozen solution by extending only the
TRAY_BUSWAY_ENDS to each row's easternmost rack east edge.
Used by the cabinet-gate tests (expect 0/112 missing) and the
deformation tests. NEVER injected into an agent workdir and NOT a
submission model — the round-30 agent must generate its own model
from the task inputs; this fixture only checks the gate.
