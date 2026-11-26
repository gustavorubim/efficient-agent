#!/bin/bash
python - <<'PY'
import json
got = json.load(open("summary.json"))
assert got["top_region"] == "South", got          # 4*2.5 + 7*8 = 66.00
assert abs(float(got["total_revenue"]) - 175.96) < 0.005, got
PY
