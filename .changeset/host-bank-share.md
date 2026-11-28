---
"@magnitudedev/cli": patch
---

Leave host RAM to other applications: the expert bank now holds 75% of the host RAM room other applications leave beside the model's committed memory, instead of every free byte (`MAGNITUDE_HOST_BANK_SHARE`, 1 to 100, sets the share; 100 restores the old behavior), and follows their use both ways. A unified GPU's carve-out (Windows DXGI dedicated memory, or an amdgpu APU's on Linux) now reads as free only as far as the device's live heap sample leaves it, so a full carve-out no longer hides what others use of host RAM.
