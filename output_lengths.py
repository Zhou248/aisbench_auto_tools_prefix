"""Deterministic per-row output budgets for the AISBench wrapper."""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import tempfile


def add_output_length_arguments(parser):
    for name, kind, help_text in (
        ('mean', int, 'Gaussian output-token mean (requires std)'),
        ('std', float, 'Gaussian output-token standard deviation'),
        ('min', int, 'Inclusive minimum output tokens; also Gaussian clip'),
        ('max', int, 'Inclusive maximum output tokens; also Gaussian clip'),
    ):
        parser.add_argument('--output_length_' + name, type=kind, default=None,
                            help=help_text)


def output_length_spec(args):
    spec = {name: getattr(args, 'output_length_' + name, None)
            for name in ('mean', 'std', 'min', 'max')}
    if all(value is None for value in spec.values()):
        return None
    if (spec['mean'] is None) != (spec['std'] is None):
        raise ValueError('output_length_mean and output_length_std are required together')
    if (spec['min'] is None) != (spec['max'] is None):
        raise ValueError('output_length_min and output_length_max are required together')
    for name in ('mean', 'min', 'max'):
        value = spec[name]
        if value is not None and value < 1:
            raise ValueError('output_length_' + name + ' must be >= 1')
    if spec['std'] is not None and (
        not math.isfinite(spec['std']) or spec['std'] < 0
    ):
        raise ValueError('output_length_std must be finite and >= 0')
    if spec['min'] is not None and spec['min'] > spec['max']:
        raise ValueError('output_length_min must be <= output_length_max')
    if getattr(args, 'test_accuracy', False):
        raise ValueError('Variable output lengths are supported for performance tests only')
    return spec


def prepare_output_dataset(source, destination, fixed_length, seed, spec=None):
    """Copy JSONL with per-row max_out_len; preserve prompts and the source file.

    A local, separately seeded RNG keeps lengths independent of input generation
    and of asynchronous request/retry order. No sampling occurs while sending.
    With spec=None this writes a fixed budget, used for prefix warmup.
    """
    from generate_dataset import sample_target_length

    fixed_length = int(fixed_length)
    if fixed_length < 1:
        raise ValueError('output_len must be >= 1')
    source = Path(source).resolve()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f'output-length:{seed}')
    lengths = []
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    spec = spec or dict.fromkeys(('mean', 'std', 'min', 'max'))
    fd, temporary = tempfile.mkstemp(prefix='.output-length-', dir=destination)
    try:
        with source.open('rb') as src, os.fdopen(fd, 'wb') as dst:
            for line_number, raw in enumerate(src, 1):
                source_hash.update(raw)
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError(f'{source}:{line_number}: expected JSON object')
                length = sample_target_length(
                    rng, fixed_length, spec['mean'], spec['std'],
                    spec['min'], spec['max'],
                )
                row['max_out_len'] = length
                lengths.append(length)
                encoded = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                dst.write(encoded)
                output_hash.update(encoded)
        if not lengths:
            raise ValueError('Cannot assign output lengths to an empty dataset')
        contract = dict(seed=seed, rng_namespace='output-length', spec=spec,
                        fixed_length=fixed_length, source_sha256=source_hash.hexdigest())
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:16]
        result = destination / f'{source.stem}-out-{digest}.jsonl'
        os.replace(temporary, result)
        manifest = dict(
            **contract, source=str(source), dataset=str(result.resolve()),
            dataset_sha256=output_hash.hexdigest(), count=len(lengths),
            requested_output_lengths=lengths, total_requested_tokens=sum(lengths),
            min=min(lengths), max=max(lengths), mean=sum(lengths) / len(lengths),
        )
        manifest_path = result.with_suffix('.output-lengths.json')
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        logging.info('Output budgets: count=%s min=%s max=%s mean=%.2f; manifest=%s',
                     len(lengths), min(lengths), max(lengths), manifest['mean'], manifest_path)
        return str(result.resolve()), manifest
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
