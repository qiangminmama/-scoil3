"""Isolated Pixal3D NAF1024 trial. Requires a private sparse_naf patched checkout."""
from pathlib import Path
import json, os, sys
root = Path('/opt/wm-data')
sets = {}
for key in ('hairface1024', 'highpoly', 'extra', 'scale'):
    d = root / ('pixal_dataset_' + key)
    sets[key] = dict(base=str(d), render_cond=str(d/'renders_cond'),
        shape_latent=str(d/'shape_latents/shape_enc_next_dc_f16c32_fp16_1024_view'),
        pbr_latent=str(d/'pbr_latents/tex_enc_next_dc_f16c32_fp16_1024_view_fix'))
sys.argv.extend(['--data_dir', json.dumps(sets)])
source = Path('train_lora.py').read_text()
split = '''
    import numpy as np
    from pixal3d.utils.data_utils import recursive_to_device
    from collections import Counter
    np.random.seed(217)
    seen, keep, excluded = set(), [], Counter()
    for i,(folder,uid,name) in enumerate(dataset.instances):
        if uid in seen:
            excluded["duplicate"] += 1
            continue
        try:
            for v in range(2):
                filename = f"view{v:02d}.npz"
                with np.load(Path(folder["pbr_latent"])/uid/filename) as a, np.load(Path(folder["shape_latent"])/uid/filename) as b:
                    if not 0 < len(a["coords"]) <= 5200 or not np.array_equal(a["coords"],b["coords"]):
                        raise ValueError
                    if not all(np.isfinite(data["feats"]).all() for data in (a,b)):
                        raise ValueError
            if not (Path(folder["render_cond"])/uid).is_dir():
                raise ValueError
        except (OSError, KeyError, ValueError):
            excluded["invalid"] += 1
            continue
        keep.append(i)
        seen.add(uid)
    rng = random.Random(217)
    train, val, samples, labels = [], [], [], []
    for group in sets:
        group_ids = sorted([i for i in keep if dataset.instances[i][2] == group], key=lambda i:dataset.instances[i][1])
        print("ELIGIBLE", group, len(group_ids), excluded, flush=True)
        assert len(group_ids) >= 5
        rng.shuffle(group_ids)
        val.extend(group_ids[:2])
        train.extend(group_ids[2:] * (4 if group == "hairface1024" else 1))
    hold = copy.copy(dataset)
    for i in val:
        folder,uid,name = hold.instances[i]
        for view in (0,1):
            np.random.seed(view)
            sample = hold.get_instance(folder,uid)
            assert int(sample["view_idx"]) == view
            sample.update(_dataset_name=name, _sha256=uid)
            samples.append(sample)
            labels.append([name,uid,view])
    dataset.instances = [dataset.instances[i] for i in train]
    dataset.loads = [dataset.loads[i] for i in train]
    print("SPLIT",len(set(train)),len(val),Counter(x[2] for x in dataset.instances),flush=True)
    assert not {x[1] for x in dataset.instances}.intersection(row[1] for row in labels)
    cfg.trainer.args.update(i_print=5,i_log=5,i_save=32,i_sample=-1)
    cfg.trainer.args.optimizer.args.lr=0.00005
    random.seed(217); torch.manual_seed(217); np.random.seed(217)
'''
evaluation = '''
    from safetensors import safe_open
    net=model_dict["denoiser"]
    layers={n:m for n,m in net.named_modules() if hasattr(m,"lora_A")}
    assert len(layers)==240
    with torch.no_grad(),safe_open(os.environ["PIXAL_COMPARE_CKPT"],framework="pt") as live:
        for name,m in layers.items():
            m.base.weight.copy_(live.get_tensor("model.shape2txt."+name+".weight"))
    def evaluate(label, strength):
        net.eval()
        scores=[]
        drop=trainer.p_uncond
        trainer.p_uncond=0.
        for m in layers.values():
            m.scaling=strength
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            for i,sample in enumerate(samples):
                seed=777+i//2
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                batch=recursive_to_device(hold.collate_fn([copy.deepcopy(sample)]),"cuda")
                terms,_=trainer.training_losses(**batch)
                scores.append(float(terms["mse"].item()))
                del batch,terms
        trainer.p_uncond=drop
        net.train()
        assert np.isfinite(scores).all()
        print("EVAL",label,np.mean(scores),np.array(scores).reshape(4,4).mean(1),flush=True)
        Path(cfg.output_dir,label+".json").write_text(json.dumps(dict(labels=labels,scores=scores)))
        return np.array(scores)
    base=evaluate("live",1.)
'''
source=source.replace("    init_ckpt = ",split+"\n    init_ckpt = ",1)
source=source.replace("    if not cfg.tryrun:",evaluation+"\n    if not cfg.tryrun:",1)
source=source.replace('self.naf_model = _BilinearNAF().eval()', 'raise')
source=source.replace("            trainer.run()", """            trainer.run()
            trainer.save()
            for label,alpha in [("half",.5),("full",1.)]:
                trial=evaluate(label,alpha)
                print("PAIRED",label,int((trial<base).sum()),flush=True)""",1)
assert 'ELIGIBLE' in source and 'PAIRED' in source
exec(compile(source,"train_lora.py","exec"))
