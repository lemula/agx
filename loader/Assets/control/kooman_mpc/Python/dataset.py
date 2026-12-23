"""Read and transform intact DL300 episodes before splitting into training windows."""
import gzip
import json

import numpy as np

DT, NX, NU, NZ, STEPS = .05, 6, 2, 38, 100


def read_episodes(files, gear):
    episodes = {}
    for file in files:
        open_text = gzip.open if file.suffix == '.gz' else open
        with open_text(file,'rt',encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                if record['gear'] != gear:
                    continue
                key = record['id']
                x = np.asarray(record['states'], dtype=np.float32).reshape(-1, NX)
                u = np.asarray(record['commands'], dtype=np.float32).reshape(-1, NU)
                if (key in episodes or len(x) != len(u)+1 or len(u) < STEPS
                    or not np.isclose(record['dt'], DT) or not np.isfinite(x).all()
                    or not np.isfinite(u).all() or max(abs(x[0,3]), abs(x[-1,3])) >= .075):
                    raise ValueError(f'Invalid or duplicate episode {key}/{gear} in {file}')
                x[:,2] = np.unwrap(x[:,2])
                episodes[key] = (x,u)
    return episodes


def split_ids(keys, rng):
    ids = rng.permutation(sorted(keys))
    train, val = int(.7*len(ids)), int(.85*len(ids))
    if train<1 or train==val or val==len(ids):
        raise ValueError('Insufficient episodes for training, validation and test')
    return tuple(sorted(group.tolist()) for group in (ids[:train], ids[train:val], ids[val:]))


def windows(episodes, ids, stride=10):
    states, commands = [], []
    for key in ids:
        x,u = episodes[key]
        for start in range(0,len(u)-STEPS+1,stride):
            sample = x[start:start+STEPS+1].copy()
            c,s = np.cos(sample[0,2]), np.sin(sample[0,2])
            sample[:,:2] = (sample[:,:2]-sample[0,:2]) @ np.array([[c,-s],[s,c]])
            sample[:,2] -= sample[0,2]
            states.append(sample)
            commands.append(u[start:start+STEPS])
    return np.stack(states), np.stack(commands)


