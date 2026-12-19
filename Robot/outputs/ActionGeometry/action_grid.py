"""Decoder and a local paired design for E1's OpenVLA LIBERO-10 checkpoint."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

NAMES = ("x", "y", "z", "rx", "ry", "rz", "g")
SCALES = (1, 8)
HERE = Path(__file__).resolve().parent


class Grid:
    """Reconstruct the command sent to env.step, including E1 gripper processing."""
    def __init__(self, environment):
        def read(name):
            file = HERE / name
            record, = [v for k, v in environment["assets"].items() if Path(k).name == name]
            buf = file.read_bytes()
            if hashlib.sha256(buf).hexdigest() != record["sha256"]:
                raise ValueError(f"version mismatch: {name}")
            return json.loads(buf)
        cfg = read("config.json")
        stat = read("dataset_statistics.json")["libero_10"]["action"]
        if stat != cfg["norm_stats"]["libero_10"]["action"]:
            raise ValueError("inconsistent quantiles")
        self.vocab = cfg["text_config"]["vocab_size"] - cfg["pad_to_multiple_of"]
        self.n = cfg["n_action_bins"]
        bins = np.linspace(-1., 1., self.n)
        centers = (bins[1:] + bins[:-1]) * .5
        lo, hi = np.array(stat["q01"]), np.array(stat["q99"])
        self.table = np.where(stat["mask"], .5 * (centers[:, None] + 1) * (hi - lo) + lo,
                              centers[:, None])
        self.cmd = self.table.copy()
        self.cmd[:, 6] = -np.sign(2 * self.table[:, 6] - 1)
        if (self.n, self.vocab) != (256, 32000) or set(self.cmd[:, 6]) != {-1., 1.}:
            raise ValueError("unsupported decoder")

    def indices(self, ids):
        ids = np.asarray(ids)
        if ids.dtype.kind not in 'iu' or ids.ndim < 1 or ids.shape[-1] != 7:
            raise ValueError("expected seven integer tokens")
        if np.any(ids < self.vocab - self.n) or np.any(ids >= self.vocab):
            raise ValueError("out-of-band id in E1 logs")
        return np.minimum(self.vocab - 1 - ids.astype(np.int64), self.n - 2)

    def decode(self, ids):
        idx = self.indices(ids)
        return self.table[idx, np.arange(7)], self.cmd[idx, np.arange(7)]

    def design(self, world, tick, ids, ordinal):
        """One nominal + 7 singles + 21 pairs per scale. No labels used.
        Alternate signs across replicates of each task. Reverse at boundaries
        for BOTH scales. Gripper uses one representative token per command.
        """
        idx = self.indices(ids)
        direction = np.where((ordinal // 10 + np.arange(6)) % 2 == 0, 1, -1)
        end = idx[:6] + direction * max(SCALES)
        direction[(end < 0) | (end > self.n - 2)] *= -1
        commands, contrasts, seen = [], [], {}
        for step in SCALES:
            alt = np.array(ids, dtype=np.int64)
            alt[:6] = self.vocab - 1 - (idx[:6] + step * direction)
            alt[6] = 31744 if self.cmd[idx[6], 6] == 1 else 31872
            refs = {}
            for size in range(3):
                for subset in itertools.combinations(range(7), size):
                    seq = np.array(ids, dtype=np.int64)
                    seq[list(subset)] = alt[list(subset)]
                    _, cmd = self.decode(seq)
                    if tuple(cmd) not in seen:
                        ref = f'{world}/{len(commands):02d}'
                        seen[tuple(cmd)] = ref
                        commands.append(dict(id=ref, world=world, tick=tick,
                                             token_ids=seq.tolist(), action=cmd.tolist()))
                    refs[subset] = seen[tuple(cmd)]
                    if size == 2:
                        i, j = subset
                        cells = [refs[t] for t in ((), (j,), (i,), (i, j))]
                        if len(set(cells)) != 4:
                            raise ValueError("degenerate contrast")
                        contrasts.append(dict(world=world, tick=tick, bins=step,
                                              i=NAMES[i], j=NAMES[j],
                                              **dict(zip(("c00","c01","c10","c11"),cells))))
        if len(commands) != 56 or len(contrasts) != 42:
            raise ValueError("failed to cover the paired design")
        return commands, contrasts
