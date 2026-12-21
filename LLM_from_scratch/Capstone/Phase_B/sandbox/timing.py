"""50-step timing of the real size on cpu and mps, one at a time. Run from Phase_B: uv run --no-sync python sandbox/timing.py"""
import resource, sys, time
import torch
from core import *

tok = MyTokenizer.load(str(TOKENIZER))
cfg = model_config(len(tok.vocab))
BATCH = int(__import__("os").environ.get("B", BATCH))
for dev in sys.argv[1:] or ["cpu", "mps"]:
    torch.manual_seed(0)
    m = ModelConstructor(cfg).to(dev)
    config = T.TrainConfig(total_steps=100, peak_lr=PEAK_LR)
    opts = T.make_optimizers(m, config)
    sc = torch.amp.GradScaler(dev, enabled=False)
    x = torch.randint(0, 1024, (BATCH, CONTEXT), device=dev); y = torch.randint(0, 1024, (BATCH, CONTEXT), device=dev)
    for i in range(55):
        if i == 5:
            if dev == "mps": torch.mps.synchronize()
            t = time.perf_counter()
        T.train_step(m, opts, sc, x, y, config, 1e-3)
    if dev == "mps": torch.mps.synchronize()
    dt = (time.perf_counter() - t) / 50
    mem = f", mps allocated {torch.mps.driver_allocated_memory()/1e9:.2f} GB" if dev == "mps" else ""
    print(f"{dev}: {m.num_params():,} params, {dt*1000:.0f} ms/step, {BATCH*CONTEXT/dt:,.0f} tok/s, peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB{mem}", flush=True)
    del m, opts
