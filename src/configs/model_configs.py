import math
import re

# --- Controlled sweeps (Phase 2) ---
# The tt-* scaling configs (CONFIGS below) change depth, width, heads, LR and steps together, so a
# "threshold" between two of them can't be attributed to any one factor. The controlled
# configs here change exactly ONE architectural factor per sweep; everything else
# (n_heads, mlp ratio, batch size, steps, dropout and a fixed learning rate) is shared.
# Naming: tt-w{dim}-d{depth}. tt-w64-d3 belongs to both sweeps and is trained once.
CONTROLLED_BASE = {
    'n_heads': 4,                 # divides every swept dim; head_dim = dim/4 is even (RoPE)
    'mlp_ratio': 4,               # mlp_dim = 4 * dim
    'learning_rate': 3e-3,        # fixed: used as-is, the LR finder is skipped (see 'lr_finder')
    'batch_size': 32,
    'train_steps': 10000,
    'max_len': 256,
    'dropout': 0.1,
    'lr_finder': False,
}
WIDTH_SWEEP_DEPTH = 3
WIDTH_SWEEP_DIMS = [8, 16, 32, 64, 128]
DEPTH_SWEEP_DIM = 64
DEPTH_SWEEP_DEPTHS = [1, 2, 3, 4, 5, 6, 7, 8]


def controlled_configkey(dim, depth):
    return f"tt-w{dim}-d{depth}"


def _controlled_config(dim, depth):
    base = {k: v for k, v in CONTROLLED_BASE.items() if k != 'mlp_ratio'}
    return {'dim': dim, 'depth': depth, 'mlp_dim': CONTROLLED_BASE['mlp_ratio'] * dim, **base}


WIDTH_SWEEP_CONFIGS = [controlled_configkey(d, WIDTH_SWEEP_DEPTH) for d in WIDTH_SWEEP_DIMS]
DEPTH_SWEEP_CONFIGS = [controlled_configkey(DEPTH_SWEEP_DIM, d) for d in DEPTH_SWEEP_DEPTHS]
CONTROLLED_CONFIGS = {
    **{controlled_configkey(d, WIDTH_SWEEP_DEPTH): _controlled_config(d, WIDTH_SWEEP_DEPTH) for d in WIDTH_SWEEP_DIMS},
    **{controlled_configkey(DEPTH_SWEEP_DIM, d): _controlled_config(DEPTH_SWEEP_DIM, d) for d in DEPTH_SWEEP_DEPTHS},
}


# All configs by name. Old tt-* scaling configs are kept unchanged for comparability.
CONFIGS = {
    'tt-2k': {
        'dim': 8,
        'depth': 2,
        'mlp_dim': 8,
        'n_heads': 4,
        'learning_rate': 6e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-5k': {
        'dim': 16,
        'depth': 2,
        'mlp_dim': 16,
        'n_heads': 4,
        'learning_rate': 4.5e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-9k': {
        'dim': 16,
        'depth': 3,
        'mlp_dim': 32,
        'n_heads': 4,
        'learning_rate': 3.5e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-14k': {
        'dim': 24,
        'depth': 3,
        'mlp_dim': 24,
        'n_heads': 4,
        'learning_rate': 2.2e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-26k': {
        'dim': 32,
        'depth': 3,
        'mlp_dim': 48,
        'n_heads': 4,
        'learning_rate': 1.5e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-92k': {
        'dim': 48,
        'depth': 3,
        'mlp_dim': 192,
        'n_heads': 8,
        'learning_rate': 1.2e-2,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-141k': {
        'dim': 64,
        'depth': 4,
        'mlp_dim': 128,
        'n_heads': 8,
        'learning_rate': 8e-3,
        'batch_size': 32,
        'train_steps': 10000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-808k': {
        'dim': 128,
        'depth': 4,
        'mlp_dim': 512,
        'n_heads': 16,
        'learning_rate': 2e-3,
        'batch_size': 32,
        'train_steps': 15000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-3M': {
        'dim': 256,
        'depth': 4,
        'mlp_dim': 1024,
        'n_heads': 16,
        'learning_rate': 1e-3,
        'batch_size': 32,
        'train_steps': 20000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-deep': {
        'dim': 128,
        'depth': 8,
        'mlp_dim': 512,
        'n_heads': 16,
        'learning_rate': 2e-3,
        'batch_size': 32,
        'train_steps': 15000,
        'max_len': 256,
        'dropout': 0.1,
    },
    'tt-10M': {
        'dim': 512,
        'depth': 6,
        'mlp_dim': 2048,
        'n_heads': 16,
        'learning_rate': 8e-4,
        'batch_size': 32,
        'train_steps': 25000,
        'max_len': 256,
        'dropout': 0.1,
    },
    # Controlled width / depth sweeps (tt-w{dim}-d{depth})
    **CONTROLLED_CONFIGS,
}


# --- LR grid for the tt-* scaling configs ---
# The LR finder picks peak LRs of 2-9e-2 for the smallest scaling configs (about 1e-3 for tt-808k).
# At those LRs tt-9k and tt-14k never learned 1-shot decoding in 10k steps; at a fixed 1e-3 every seed
# did. The parameter threshold was mostly an LR effect. So the scaling sweep is also run on a fixed LR
# grid, and one LR per config is chosen on validation data (scripts/aggregate_seeds.py).
# A grid config is named {base}-lr{lr}, e.g. tt-14k-lr1e-3: the base config at that fixed learning
# rate, without the LR finder. Nothing else changes, so it has the base config's parameter count.
SCALING_LR_GRID = [3e-4, 1e-3, 3e-3]
# Extra LRs per base config in the full grid (run_sweep's scaling_lr). On decoding these configs did best
# at 3e-3, the top of the grid, so they also ran at 1e-2 to check that the best LR lies inside the grid.
SCALING_LR_EXTRA = {base: [1e-2] for base in ['tt-2k', 'tt-5k', 'tt-9k', 'tt-26k', 'tt-92k']}
# The LR probe (run_sweep's scaling_lr_probe) also tries 1e-2: on decoding the full grid's best LR for
# the small configs was its top value, 3e-3, and 1e-2 is where they get worse again.
SCALING_LR_PROBE_GRID = SCALING_LR_GRID + [1e-2]
# Extra probe LRs per base config. With that grid the probe picked 1e-2, its top value, for tt-2k ... tt-26k
# on addition (and for some of them on mapping and decoding), so these configs are also probed at 3e-2
# to check that the best LR lies inside the grid.
SCALING_LR_PROBE_EXTRA = {base: [3e-2] for base in ['tt-2k', 'tt-5k', 'tt-9k', 'tt-14k', 'tt-26k']}
# The controlled width / depth configs get the same probe (run_sweep's width_lr_probe / depth_lr_probe)
# instead of their fixed 3e-3: on the tt-* ladder the best LR moved with size (1e-2 or 3e-2 up to tt-26k on
# mapping and addition, 3e-3 around 100k, 1e-3 for tt-808k), so a fixed LR would mix an LR effect into the
# width and depth results. 3e-2 is probed too for the three narrowest configs (3.8k-43k parameters).
CONTROLLED_LR_PROBE_EXTRA = {controlled_configkey(d, WIDTH_SWEEP_DEPTH): [3e-2] for d in (8, 16, 32)}


def lr_configkey(base, lr):
    """LR-grid config name: lr_configkey('tt-14k', 3e-4) -> 'tt-14k-lr3e-4'."""
    exponent = math.floor(math.log10(lr))
    return f"{base}-lr{lr / 10 ** exponent:g}e{exponent}"


def split_lr_configkey(configkey):
    """(base config, lr) for an LR-grid name like tt-14k-lr1e-3, else (configkey, None)."""
    m = re.fullmatch(r"(.+)-lr(\d+(?:\.\d+)?e-?\d+)", configkey)
    return (m.group(1), float(m.group(2))) if m else (configkey, None)


def config(configkey):
    """Return model configuration based on the given scale."""
    configs = CONFIGS
    if configkey not in configs:
        base, lr = split_lr_configkey(configkey)
        if lr is not None and base in configs:
            return {**configs[base], 'learning_rate': lr, 'lr_finder': False}
        raise ValueError(f"Unknown configuration '{configkey}'. Available configurations: {list(configs.keys())}")

    return configs[configkey]


def all_configkeys():
    """Every registered config name (old tt-* scaling configs and controlled sweeps)."""
    return list(CONFIGS.keys())


def count_params(configkey_or_cfg, vocab_size=80, use_rope=True):
    """
    Exact trainable parameter count of TinyTransformer for a config (no model is built).
    vocab_size defaults to the unified vocabulary of get_task_vocab (80 tokens).
    Embedding + per block (2 LayerNorms, qkv, proj, 2-layer MLP with biases) + final LayerNorm + untied head.
    """
    cfg = config(configkey_or_cfg) if isinstance(configkey_or_cfg, str) else configkey_or_cfg
    d, m, depth = cfg['dim'], cfg['mlp_dim'], cfg['depth']
    per_block = 2 * (2 * d) + 3 * d * d + d * d + (d * m + m) + (m * d + d)
    n = vocab_size * d + depth * per_block + 2 * d + d * vocab_size
    if not use_rope:
        n += cfg.get('max_len', 256) * d
    return n


if __name__ == "__main__":
    # python -m src.configs.model_configs  -> parameter count table for every config
    print(f"{'config':12s} {'dim':>5s} {'depth':>5s} {'heads':>5s} {'mlp':>5s} {'lr':>8s} {'steps':>6s} {'params':>10s}")
    for key in all_configkeys():
        c = config(key)
        print(f"{key:12s} {c['dim']:5d} {c['depth']:5d} {c['n_heads']:5d} {c['mlp_dim']:5d} {c['learning_rate']:8.1e} {c['train_steps']:6d} {count_params(key):10,d}")
