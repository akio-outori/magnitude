---
"@magnitudedev/cli": patch
---

Fit the workspace arena to the device's largest allocation: when a load's arena at the default launch rows exceeds it (RADV caps one allocation at 4 GiB), plan again at fewer launch rows instead of failing the load.
