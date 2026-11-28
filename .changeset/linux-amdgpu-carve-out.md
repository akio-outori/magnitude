---
"@magnitudedev/cli": patch
---

Count the BIOS carve-out of AMD integrated GPUs on Linux: Strix Halo and other amdgpu APUs now plan against the memory reserved for the GPU (`mem_info_vram_total`) as the device's own, on top of host RAM, instead of host RAM alone (#44).
