"""Run from an isolated sparse_naf.py patched training checkout."""
from pathlib import Path
import sys

source = Path("train_lora.py").read_text()
split = '''
    import numpy as np
    from pixal3d.utils.data_utils import recursive_to_device
    np.random.seed(42)
    ids = sorted(set(row[1] for row in dataset.instances))
    assert len(ids) >= 20
    holdout = set(random.Random(217).sample(ids, max(4, len(ids)//5)))
    indices = [i for i, row in enumerate(dataset.instances) if row[1] not in holdout]
    eval_dataset = copy.copy(dataset)
    dataset.instances = [dataset.instances[i] for i in indices]
    dataset.loads = [dataset.loads[i] for i in indices]
    samples = []
    for root, uid, name in eval_dataset.instances:
        if uid in holdout:
            sample = eval_dataset.get_instance(root, uid)
            sample.update(_dataset_name=name, _sha256=uid)
            samples.append(sample)
    print("SPLIT", len(indices), len(samples), flush=True)
    cfg.trainer.args.update(i_print=5, i_log=5, i_save=20, i_sample=-1)
'''
evaluation = '''
    def measure(label):
        net = model_dict["denoiser"]
        net.eval()
        scores = []
        saved_p = getattr(trainer, "p_uncond", None)
        trainer.p_uncond = 0.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, sample in enumerate(samples):
                for seed in (101, 202):
                    random.seed(seed+i)
                    torch.manual_seed(seed+i)
                    np.random.seed(seed+i)
                    batch = recursive_to_device(eval_dataset.collate_fn([copy.deepcopy(sample)]), "cuda")
                    terms, _ = trainer.training_losses(**batch)
                    scores.append(float(terms["mse"].item()))
                    del terms, batch
        if saved_p is not None:
            trainer.p_uncond = saved_p
        net.train()
        assert np.isfinite(scores).all()
        print("EVAL", label, float(np.mean(scores)), float(np.median(scores)), flush=True)
        with open(os.path.join(cfg.output_dir, label+".json"), "w") as file:
            json.dump({"heldOut": sorted(holdout), "scores": scores,
                       "peakBytes":torch.cuda.max_memory_allocated()}, file)
        return np.array(scores)
    baseline = measure("base")
    if os.environ.get("PIXAL_COMPARE_CKPT"):
        from safetensors import safe_open
        # Evaluate the actual bf16 merged matrices with no residual adapter.
        layers = {n: m for n, m in model_dict["denoiser"].named_modules() if hasattr(m, "lora_A")}
        assert len(layers) > 0
        weights = torch.load(os.environ["PIXAL_CANDIDATE"], map_location="cpu", weights_only=True)["lora"]
        assert len(weights) == len(layers)*2
        with torch.no_grad():
            for name, layer in layers.items():
                key = "denoiser." + name
                a, b = weights[key+".lora_A"], weights[key+".lora_B"]
                layer.base.weight.add_((b @ a * layer.scaling).to(layer.base.weight.device))
                layer.lora_B.zero_()
        trial = measure("merged40")
        with torch.no_grad(), safe_open(os.environ["PIXAL_COMPARE_CKPT"], framework="pt") as checkpoint:
            for name, layer in layers.items():
                tensor = checkpoint.get_tensor("model.shape2txt."+name+".weight")
                assert tensor.shape == layer.base.weight.shape
                layer.base.weight.copy_(tensor)
        live = measure("tex1600")
        print("MERGED_PAIRED", int((trial < live).sum()), len(live), flush=True)
        raise SystemExit(0)

'''
source = source.replace("    init_ckpt = ", split + "\n    init_ckpt = ", 1)
source = source.replace("    if not cfg.tryrun:", evaluation + "\n    if not cfg.tryrun:", 1)
source = source.replace("            trainer.run()", """            trainer.run()
            trainer.save()
            adapted = measure("candidate")
            print("PAIRED", int((adapted < baseline).sum()), len(adapted), flush=True)""", 1)
assert "SPLIT" in source and "PAIRED" in source
exec(compile(source, "train_lora.py", "exec"))
