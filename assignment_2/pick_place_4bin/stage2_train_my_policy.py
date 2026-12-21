import argparse
import collections
import json
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# training dropout and noise
DROPOUT = 0.1
OBS_NOISE = 0.05

# noising exemption dimensions (noise = 0): target bin one-hot object[10:14], eef quat
RAW_OBS = np.zeros(23, dtype=bool)
RAW_OBS[10:14] = RAW_OBS[17:21] = True

# pre-defined architectures (network type, mlp dims, lstm hidden units, lstm layers)
BACKBONES = {
    "mlp": ("mlp", [512, 512, 512], None, None),
    "lstm": ("lstm", None, 200, 2),
    "lstm_stage2": ("lstm", None, 400, 2), # same to stage2_train_bc.py
}

# pre-process: fill intermediate zeros between same actions
FILL_GAPS = 2

# lstm training window
SEQ_LEN = 10

# more settings from stage2_train_bc.py
GMM_MODES, GMM_MIN_STD = 5, 0.02
STEPS_PER_EPOCH, BATCH_SIZE, LR = 100, 100, 1e-4


class PolicyNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        in_dim = cfg["obs_dim"] * cfg["obs_history"]
        if cfg["backbone"] == "mlp":
            layers = []
            for h in cfg["mlp_dims"]:
                layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(cfg["dropout"])]
                in_dim = h
            self.trunk = nn.Sequential(*layers)
        else:
            self.lstm = nn.LSTM(
                in_dim, cfg["lstm_hidden"], cfg["lstm_layers"], batch_first=True,
                dropout=cfg["dropout"]
            )
            self.drop = nn.Dropout(cfg["dropout"])
            in_dim = cfg["lstm_hidden"]
        self.out = nn.Linear(in_dim, cfg["out_dim"])

    def forward(self, x, hidden=None):
        if hasattr(self, "trunk"):
            # MLP mode
            return self.out(self.trunk(x)), None
        # LSTM mode
        y, hidden = self.lstm(x, hidden)
        return self.out(self.drop(y)), hidden


def _gmm(out, cfg):
    n, k, d = out.shape[0], cfg["gmm_modes"], cfg["chunk"] * cfg["act_dim"]
    means = torch.tanh(out[:, k:k + k * d].reshape(n, k, d))
    stds = F.softplus(out[:, k + k * d:].reshape(n, k, d)) + cfg["gmm_min_std"]
    comp = torch.distributions.Independent(torch.distributions.Normal(means, stds), 1)
    return torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=out[:, :k]), comp)


def compute_loss(cfg, out, target):
    out = out.reshape(-1, out.shape[-1])
    target = target.reshape(len(out), -1)
    if cfg["head"] == "reg":
        return F.mse_loss(torch.tanh(out), target)
    else:
        return -_gmm(out, cfg).log_prob(target).mean()


def decode_chunk(cfg, out):
    H, acts = cfg["chunk"], np.zeros((cfg["chunk"], 7))
    if cfg["head"] == "reg":
        vals = torch.tanh(out).reshape(H, -1).cpu().numpy()
    else:
        dist = _gmm(out[None], cfg)
        k = int(dist.mixture_distribution.probs[0].argmax())  # most likely component
        vals = dist.component_distribution.base_dist.loc[0, k].reshape(H, -1).cpu().numpy()
    acts[:, cfg["act_dims"]] = vals
    return acts


class PolicyRunner:
    def __init__(self, ckpt, device="cpu"):
        self.cfg, self.device = ckpt["config"], torch.device(device)
        self.model = PolicyNet(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.obs_keys = ckpt["obs_keys"]
        self.start_episode()

    def start_episode(self):
        self.history = collections.deque(maxlen=self.cfg["obs_history"])
        self.queue, self.hidden, self.t = collections.deque(), None, 0

    @torch.no_grad()
    def __call__(self, obs):
        x = np.concatenate([np.asarray(obs[k], dtype=np.float32) for k in self.obs_keys])
        self.history.append(x)
        
        # padding
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0])
        
        inp = torch.as_tensor(np.concatenate(self.history), device=self.device)
        if self.cfg["backbone"] == "lstm":
            if self.t % self.cfg["seq_len"] == 0:
                self.hidden = None
            y, self.hidden = self.model(inp[None, None], self.hidden)
            out = y[0, -1]
        if not self.queue:
            if self.cfg["backbone"] == "mlp":
                out = self.model(inp[None])[0][0]
            self.queue.extend(decode_chunk(self.cfg, out)[: self.cfg["exec_steps"]])
        self.t += 1
        return self.queue.popleft()


def fill_gaps(pos, k):
    """pos (T, 3): fill all-zero runs of <= k steps whose moves on both sides have the same sign vector."""
    pos, idx = pos.copy(), np.nonzero(np.any(pos != 0, axis=1))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 0 < b - a - 1 <= k and np.array_equal(np.sign(pos[a]), np.sign(pos[b])):
            pos[a + 1:b] = pos[a]
    return pos


def load_split(path, split, obs_keys):
    demos = []
    with h5py.File(path, "r") as f:
        for name in (n.decode() for n in f["mask"][split][()]):
            g = f["data"][name]
            act = np.clip(g["actions"][()], -1, 1)
            act[:, :3] = fill_gaps(act[:, :3], FILL_GAPS)
            obs = np.concatenate([g["obs"][k][()] for k in obs_keys], 1)
            demos.append((obs.astype(np.float32), act))
    return demos


def build_samples(demos, cfg):
    xs, ys = [], []
    for obs, act in demos:
        T = len(act)
        tgt = act[:, cfg["act_dims"]].astype(np.float32)
        future = np.minimum(np.arange(T)[:, None] + np.arange(cfg["chunk"]), T - 1)
        past = np.maximum(np.arange(T)[:, None] - np.arange(cfg["obs_history"])[::-1], 0)
        x, tgt = obs[past].reshape(T, -1), tgt[future]
        if cfg["backbone"] == "lstm":
            win = np.minimum(np.arange(T)[:, None] + np.arange(cfg["seq_len"]), T - 1)
            x, tgt = x[win], tgt[win]
        xs.append(x)
        ys.append(tgt)
    return np.concatenate(xs), np.concatenate(ys)


def evaluate(env, ckpt, args, device):
    from stage3_evaluate import rollout

    policy, t0 = PolicyRunner(ckpt, device=device), time.time()
    np.random.seed(args.rollout_seed)  # same scenes at every evaluation of a run
    res = []
    for _ in range(args.rollout_n):
        env.reset()
        target = int(env.base_env.target_bin_id)
        ok, got, _ = rollout(env, policy, args.horizon)
        res.append((ok, got == target, env.base_env.timestep))
    ok, reached, steps = np.mean(res, 0)
    return {"success_rate": ok, "reached_rate": reached, "mean_steps": steps, "seconds": time.time() - t0}


def main(args):
    from robomimic.scripts.split_train_val import split_train_val_from_hdf5
    from stage2_train_bc import OBS_KEYS, ensure_env_args, extract_observations, has_observations

    dataset = os.path.abspath(args.dataset)
    if has_observations(dataset):
        print(f"[my policy] {dataset} already has observations, using it as-is")
    else:
        ensure_env_args(dataset)
        converted = os.path.join(os.path.dirname(dataset), os.path.basename(dataset).replace(".hdf5", "") + "_low_dim.hdf5")
        if os.path.exists(converted):
            print(f"[my policy] reusing existing {converted}")
        else:
            extract_observations(dataset, converted)
            split_train_val_from_hdf5(converted, val_ratio=0.1)
        dataset = converted

    # setting training configurations
    assert 1 <= args.exec_steps <= args.chunk
    net, mlp_dims, lstm_hidden, lstm_layers = BACKBONES[args.backbone]
    obs_history = 2 if net == "mlp" else 1
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = load_split(dataset, "train", OBS_KEYS)
    valid = load_split(dataset, "valid", OBS_KEYS)
    all_obs = np.concatenate([o for o, _ in train])
    data_std = all_obs.std(0)

    act_dims = [0, 1, 2, 6]  # rotation exception
    cfg = dict(
        backbone=net, preset=args.backbone, head=args.head, 
        obs_dim=all_obs.shape[1], obs_history=obs_history,
        seq_len=SEQ_LEN, mlp_dims=mlp_dims, lstm_hidden=lstm_hidden,
        lstm_layers=lstm_layers, dropout=DROPOUT, 
        chunk=args.chunk, exec_steps=args.exec_steps,
        act_dims=act_dims, act_dim=len(act_dims), 
        gmm_modes=GMM_MODES, gmm_min_std=GMM_MIN_STD
    )
    d = args.chunk * len(act_dims)
    cfg["out_dim"] = GMM_MODES * (1 + 2 * d) if args.head == "gmm" else d

    to_t = lambda a: torch.as_tensor(a, device=device)
    x_tr, y_tr = build_samples(train, cfg)
    x_va, y_va = build_samples(valid, cfg)
    x_tr, x_va, y_tr, y_va = to_t(x_tr), to_t(x_va), to_t(y_tr), to_t(y_va)
    noise_scale = to_t(np.tile(np.where(RAW_OBS, 0.0, OBS_NOISE * data_std), obs_history)).float()

    model = PolicyNet(cfg).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(optim, [int(args.epochs * 0.65), int(args.epochs * 0.9)], 0.3)
    ckpt_of = lambda epoch: {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                             "config": cfg, "obs_keys": list(OBS_KEYS), "epoch": epoch}

    run_dir = os.path.join(
        os.path.abspath(args.output_dir), 
        args.name or f"my_{args.backbone}_{args.head}", 
        time.strftime("%Y%m%d%H%M%S")
    )
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(models_dir)
    json.dump(
        {"args": vars(args), "policy": cfg, "dataset": dataset}, 
        open(os.path.join(run_dir, "config.json"), "w"), 
        indent=2
    )
    log = open(os.path.join(run_dir, "log.jsonl"), "w")
    print(f"[my policy] {len(train) + len(valid)} demos ({len(train)} train / {len(valid)} valid), dims={act_dims}")
    print(
        f"[my policy] {args.backbone}/{args.head}, in {cfg['obs_dim']}x{obs_history}, out {cfg['out_dim']}, "
        f"{sum(p.numel() for p in model.parameters()):,} params, {device} -> {run_dir}\n"
    )

    env = None
    if args.rollout_n > 0:
        from stage3_evaluate import build_env_from_scratch
        env = build_env_from_scratch(render_offscreen=False)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for _ in range(STEPS_PER_EPOCH):
            idx = torch.randint(0, len(x_tr), (BATCH_SIZE,), device=device)
            out, _ = model(x_tr[idx] + torch.randn_like(x_tr[idx]) * noise_scale)
            loss = compute_loss(cfg, out, y_tr[idx])
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            valid_loss = compute_loss(cfg, model(x_va)[0], y_va).item()
        rec = dict(
            epoch=epoch, train_loss=float(np.mean(losses)), valid_loss=valid_loss,
            lr=optim.param_groups[0]["lr"], seconds=time.time() - t0
        )

        if env is not None and epoch % args.rollout_rate == 0:
            rec["rollout"] = r = evaluate(env, ckpt_of(epoch), args, device)
            print(
                f"  epoch {epoch:4d} rollout: success {r['success_rate']:.2f}  reached {r['reached_rate']:.2f}  "
                f"mean steps {r['mean_steps']:.0f}  ({r['seconds']:.0f}s)"
            )
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(ckpt_of(epoch), os.path.join(models_dir, f"model_epoch_{epoch}.pth"))
        if epoch % 100 == 0 or epoch == 1:
            print(
                f"epoch {epoch:4d}  train {rec['train_loss']:.4f}  valid {rec['valid_loss']:.4f}  "
                f"lr {rec['lr']:.1e}  {rec['seconds']:.1f}s"
            )
        log.write(json.dumps(rec) + "\n")
        log.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add = p.add_argument
    add("--dataset", required=True)
    add("--output-dir", default="./trained_models")
    add("--name", default=None)
    add("--head", default="reg", choices=["reg", "gmm"])
    add("--backbone", default="mlp", choices=list(BACKBONES))
    add("--chunk", type=int, default=8)
    add("--exec-steps", type=int, default=4)
    add("--epochs", type=int, default=1200)
    add("--seed", type=int, default=1)
    add("--rollout-n", type=int, default=25)
    add("--rollout-rate", type=int, default=50)
    add("--rollout-seed", type=int, default=1000)
    add("--horizon", type=int, default=500)
    add("--save-every", type=int, default=100)
    main(p.parse_args())
