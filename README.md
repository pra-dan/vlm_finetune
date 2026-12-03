An attempt to create a LoRA adapter for `Qwen/Qwen2.5-VL-3B-Instruct` that classifies soccer broadcast frames. Trying to answer:

> Can one 3B VLM call replace a dedicated scene classifier, and what does it cost to serve?

## Data
A comprehensive dataset of soccer event images for advancing automatic
recognition systems* (Data in Brief vol. 60, 2025, doi:10.1016/j.dib.2025.111518; open copy:
PMC11999477). It has 640×360 JPGs from ~45–50 YouTube matches, with two sets:

- Set 1: **view:** Long · Medium · Shorter · Outer
- Set 2: **event:** Goal · Player celebration · Plenty stock (sic: read the paper's definition) · Goal attempt · Free kick · Corner · Red card · Offside · Yellow card · Spectator

I'll use Set 2.