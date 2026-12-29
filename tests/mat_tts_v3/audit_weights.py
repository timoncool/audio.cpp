"""Independent serialized-tensor audit, not using the converter's packing code."""
import argparse
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
from safetensors.torch import load_file


def compare(root, file):
    tensors = {t.name: t for t in gguf.GGUFReader(file).tensors}
    stats = Counter()
    values = 0

    def check(name, expected):
        nonlocal values
        t = tensors.pop(name)
        data = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        expected = np.asarray(expected, dtype=np.float32).reshape(data.shape if not expected.ndim else expected.shape)
        np.testing.assert_array_equal(data, expected, err_msg=name)
        if not np.isfinite(data).all():
            raise ValueError(name)
        values += data.size
        stats[t.tensor_type.name] += 1

    for source, prefix in [('int8', ''), ('vocos_ru', 'vocos.')]:
        state = load_file(root / 'weights' / (source + '.safetensors'), device='cpu')
        for key, tensor in state.items():
            if key.endswith(('.weight_scale', '._ema_steps')):
                continue
            if key.endswith('.weight_q'):
                key = key[:-2]
                tensor = tensor.float() * state[key + '_scale'].float()
            check(prefix + key, tensor.float().numpy())
    with np.load(root / 'weights/voice_prior_gmm.npz', allow_pickle=False) as prior:
        for name in ('all', 'female', 'male'):
            check('prior.' + name, prior[name + '_centroids'])
    if tensors:
        raise ValueError(list(tensors))
    print(dict(stats), values, 'values: exact')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('gguf', type=Path)
    args = parser.parse_args()
    compare(args.root, args.gguf)
