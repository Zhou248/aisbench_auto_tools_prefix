import argparse
import asyncio
import hashlib
import importlib.util
import json
import logging
import contextlib
import io
import os
import runpy
import sys
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
from types import ModuleType
import unittest
from unittest.mock import patch

from output_lengths import add_output_length_arguments, output_length_spec, prepare_output_dataset


class OutputLengthsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.jsonl'
        self.rows = [dict(question=f'prompt {i}', answer='none') for i in range(32)]
        self.source.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        self.original = self.source.read_bytes()

    def spec(self, *options):
        parser = argparse.ArgumentParser()
        add_output_length_arguments(parser)
        return output_length_spec(parser.parse_args(options))

    def prepare(self, spec, seed=42, fixed=1024):
        path, manifest = prepare_output_dataset(self.source, self.root / 'out', fixed, seed, spec)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        return path, manifest, rows

    def test_no_options_keep_fixed_mode(self):
        self.assertIsNone(self.spec())

    def test_uniform_bounds_prompt_preservation_and_manifest(self):
        spec = self.spec('--output_length_min', '256', '--output_length_max', '1024')
        path, manifest, rows = self.prepare(spec)
        values = [row.pop('max_out_len') for row in rows]
        self.assertTrue(all(256 <= n <= 1024 for n in values))
        self.assertGreater(len(set(values)), 1)
        self.assertEqual(rows, self.rows)
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(manifest['requested_output_lengths'], values)
        self.assertEqual(manifest['total_requested_tokens'], sum(values))
        self.assertEqual(manifest['dataset_sha256'], hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def test_seed_is_repeatable_and_independent_of_global_random(self):
        spec = self.spec('--output_length_min', '1', '--output_length_max', '1024')
        first = self.prepare(spec)
        random.seed(9857)
        for _ in range(123):
            random.random()
        second = self.prepare(spec)
        third = self.prepare(spec, seed=43)
        self.assertEqual(first, second)
        self.assertNotEqual(first[1]['requested_output_lengths'], third[1]['requested_output_lengths'])

    def test_gaussian_uses_existing_input_sampler_and_clip(self):
        from generate_dataset import sample_target_length
        spec = self.spec('--output_length_mean', '512', '--output_length_std', '1000',
                         '--output_length_min', '128', '--output_length_max', '1024')
        _, manifest, _ = self.prepare(spec)
        rng = random.Random('output-length:42')
        expected = [sample_target_length(rng, 1024, 512, 1000.0, 128, 1024) for _ in self.rows]
        self.assertEqual(manifest['requested_output_lengths'], expected)

    def test_zero_std_and_warmup_one(self):
        spec = self.spec('--output_length_mean', '333', '--output_length_std', '0')
        self.assertEqual(self.prepare(spec)[1]['requested_output_lengths'], [333] * 32)
        self.assertEqual(self.prepare(None, fixed=1)[1]['requested_output_lengths'], [1] * 32)

    def test_invalid_parameters_fail(self):
        cases = [('--output_length_mean', '10'), ('--output_length_std', '2'),
                 ('--output_length_min', '1'), ('--output_length_max', '2'),
                 ('--output_length_min', '3', '--output_length_max', '2'),
                 ('--output_length_min', '0', '--output_length_max', '2'),
                 ('--output_length_mean', '10', '--output_length_std', '-1'),
                 ('--output_length_mean', '10', '--output_length_std', 'nan'),
                 ('--output_length_mean', '10', '--output_length_std', 'inf')]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.spec(*case)

    def test_empty_and_invalid_json_fail_without_partial_output(self):
        for content in ['', 'not json\n', '[]\n']:
            self.source.write_text(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.prepare(None)
            self.assertFalse(list((self.root / 'out').glob('.output-length-*')))

    def test_existing_row_budget_is_explicitly_overridden(self):
        self.source.write_text(json.dumps(dict(question='same', answer='none', max_out_len=999)))
        _, _, rows = self.prepare(None, fixed=1)
        self.assertEqual(rows[0]['max_out_len'], 1)

    def test_main_keeps_warmup_one_and_fixed_mode_unchanged(self):
        import generate_dataset
        import cal_prefix_hit_rate
        prefix = self.root / 'prefix.jsonl'
        prefix.write_text(json.dumps(self.rows[0]) + '\n')
        for variable in (False, True):
            with self.subTest(variable=variable):
                work = self.root / str(variable)
                work.mkdir()
                api_dir = work / 'benchmark/ais_bench/benchmark/configs/models/vllm_api'
                api_dir.mkdir(parents=True)
                template = Path(generate_dataset.__file__).with_name('default_api.py')
                (work / 'default_api.py').write_bytes(template.read_bytes())
                cfg = ModuleType('config')
                for key, value in dict(DATASET_PATH=str(work / 'data'), WORK_PATH=str(work / 'benchmark'),
                                       MODEL_PATH='/test/model', MODEL_NAME='test-model', API_KEY='',
                                       HOST_IP='127.0.0.1', HOST_PORT='1', URL='', POD_INFO=[],
                                       OUTPUT_DIR=str(work / 'outputs'), DEFAULT_PERFORMANCE_TEST='default_perf').items():
                    setattr(cfg, key, value)
                saver = ModuleType('save_file')
                saver.get_data = lambda *args: ({}, str(work))
                saver.save_csv = saver.save_log = lambda *args: None
                calls = []

                def capture(command, **kwargs):
                    data_path = work / 'benchmark/ais_bench/datasets/gsm8k/test.jsonl'
                    rows = [json.loads(line) for line in data_path.read_text().splitlines()]
                    calls.append((command, rows))
                    return SimpleNamespace(returncode=0)

                script = Path(__file__).with_name('aisbench_test.py')
                argv = [str(script), '--input_len', '16', '--output_len', '64', '--data_num', '32',
                        '--concurrency', '4', '--dataset_type', 'prefix_cache', '--prefix_test',
                        '--repeat_rate', '100%', '--seed', '42']
                if variable:
                    argv += ['--output_length_min', '2', '--output_length_max', '17']
                previous = Path.cwd()
                try:
                    os.chdir(work)
                    with patch.dict(sys.modules, {'config': cfg, 'save_file': saver}), \
                            patch.object(sys, 'argv', argv), \
                            patch.object(generate_dataset, 'create_multi_prefix_dataset',
                                         return_value=(str(prefix), str(self.source))), \
                            patch.object(cal_prefix_hit_rate, 'get_prefix_queries_total', return_value=({'0': 1}, {'0': 0})), \
                            patch.object(cal_prefix_hit_rate, 'get_prefix_hits_total', return_value=({'0': 1}, {'0': 0})), \
                            patch('subprocess.run', side_effect=capture), \
                            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        runpy.run_path(str(script), run_name='__main__')
                finally:
                    os.chdir(previous)
                self.assertEqual(len(calls), 2)
                if variable:
                    self.assertIn('gsm8k_gen_0_shot_cot_str_perf_variable_output', calls[1][0])
                    self.assertEqual([r['max_out_len'] for r in calls[0][1]], [1])
                    self.assertTrue(all(2 <= r['max_out_len'] <= 17 for r in calls[1][1]))
                else:
                    self.assertNotIn('str_perf_variable_output', calls[1][0])
                    self.assertTrue(all('max_out_len' not in r for _, rows in calls for r in rows))

    def test_actual_aisbench_reader_inferencer_and_stream_text_request_bodies(self):
        from datasets import Dataset, DatasetDict
        from ais_bench.benchmark.openicl.icl_dataset_reader import DatasetReader
        from ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer import GenInferencer
        from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChat

        _, manifest, rows = self.prepare(self.spec('--output_length_min', '2', '--output_length_max', '17'))
        reader = DatasetReader(DatasetDict(test=Dataset.from_list(rows), train=Dataset.from_list(rows)),
                               input_columns=['question', 'max_out_len'], output_column='answer')
        model = VLLMCustomAPIChat.__new__(VLLMCustomAPIChat)
        model.model = 'test-only'
        model.max_out_len = 9999
        model.generation_kwargs = dict(temperature=0, ignore_eos=True)
        model.response_anomaly_enabled = False
        model.lora_data_map = None
        model.logger = logging.getLogger('test')
        model.parse_template = lambda prompt, mode: prompt
        retriever = SimpleNamespace(
            dataset=SimpleNamespace(abbr='gsm8k'), dataset_reader=reader,
            retrieve=lambda: [[] for _ in rows], generate_ice=lambda _: '',
            generate_prompt_for_generate_task=lambda idx, ice, **kwargs: rows[idx]['question'],
            get_gold_ans=lambda: ['none'] * len(rows),
        )
        inferencer = GenInferencer.__new__(GenInferencer)
        inferencer.model = model
        inferencer.logger = logging.getLogger('test')
        inferencer.gen_field_replace_token = ''
        data = inferencer.get_data_list(retriever)
        self.assertEqual([row['max_out_len'] for row in data], manifest['requested_output_lengths'])

        async def bodies():
            # Deliberately reversed dispatch and repeated requests mimic retries:
            # budgets must stay attached to rows rather than dispatch order.
            for stream in (False, True):
                model.stream = stream
                order = list(reversed(data)) + data[:2]
                payloads = await asyncio.gather(*[
                    model.get_request_body(row['prompt'], row['max_out_len'], SimpleNamespace(input=None))
                    for row in order])
                for row, body in zip(order, payloads):
                    self.assertEqual(body['max_tokens'], row['max_out_len'])
                    self.assertTrue(body['ignore_eos'])
                    self.assertEqual(body['messages'], [dict(role='user', content=row['prompt'])])
                    self.assertNotIn('max_out_len', body)
                    self.assertEqual(body['stream'], stream)
        asyncio.run(bodies())


if __name__ == '__main__':
    unittest.main(verbosity=2)
