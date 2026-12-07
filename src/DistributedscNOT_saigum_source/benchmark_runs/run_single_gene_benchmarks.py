#!/usr/bin/env python
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def bootstrap_local_runtime_paths():
    cache_root = Path.cwd() / 'benchmark_runs' / 'cache' / 'runtime'
    local_env = {
        'XDG_CACHE_HOME': cache_root / 'xdg',
        'TORCH_HOME': cache_root / 'torch',
        'MPLCONFIGDIR': cache_root / 'matplotlib',
        'NUMBA_CACHE_DIR': cache_root / 'numba',
        'PYTHONPYCACHEPREFIX': cache_root / 'pycache',
        'PYTHON_EGG_CACHE': cache_root / 'egg-cache',
    }
    for key, value in local_env.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(value))


bootstrap_local_runtime_paths()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from gears import GEARS, PertData
from gears.inference import (
    compute_metrics,
    deeper_analysis,
    distribution_distance_analysis,
    evaluate,
    non_dropout_analysis,
)


BUILTIN_DATASETS = [
    'norman',
    'adamson',
    'dixit',
    'replogle_k562_essential',
    'replogle_rpe1_essential',
]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def ensure_local_runtime_paths(repo_root, cache_root):
    repo_root = Path(repo_root).resolve()
    cache_root = Path(cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    local_env = {
        'XDG_CACHE_HOME': str(cache_root / 'xdg'),
        'TORCH_HOME': str(cache_root / 'torch'),
        'MPLCONFIGDIR': str(cache_root / 'matplotlib'),
        'NUMBA_CACHE_DIR': str(cache_root / 'numba'),
        'PYTHONPYCACHEPREFIX': str(cache_root / 'pycache'),
        'PYTHON_EGG_CACHE': str(cache_root / 'egg-cache'),
    }
    for key, value in local_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value


def to_serializable(value):
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        json.dump(to_serializable(payload), handle, indent=2, sort_keys=True)


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(to_serializable(payload), sort_keys=True) + '\n')


def log_event(tracker_path, event, **fields):
    payload = {
        'time': utc_now(),
        'event': event,
    }
    payload.update(fields)
    append_jsonl(tracker_path, payload)
    details = ' '.join(f'{key}={value}' for key, value in fields.items())
    print(f'[{payload["time"]}] {event} {details}'.rstrip(), flush=True)


def log_dataset_step(output_root, dataset_name, step, **fields):
    tracker_path = Path(output_root) / dataset_name / 'dataset_events.jsonl'
    log_event(tracker_path, step, dataset=dataset_name, **fields)


def single_genes_from_conditions(conditions):
    genes = set()
    for condition in conditions:
        if condition == 'ctrl':
            continue
        parts = [part for part in condition.split('+') if part != 'ctrl']
        if len(parts) == 1:
            genes.add(parts[0])
    return sorted(genes)


def save_split_genes(path, set2conditions):
    split_genes = {}
    for split_name, conditions in set2conditions.items():
        split_genes[split_name] = single_genes_from_conditions(conditions)
    write_json(path, split_genes)


def aggregate_metric_dict(metric_dict):
    keys = set()
    for values in metric_dict.values():
        keys.update(values.keys())

    summary = {}
    for key in sorted(keys):
        vals = [values[key] for values in metric_dict.values() if key in values]
        vals = [v for v in vals if not pd.isna(v)]
        summary[key] = float(np.mean(vals)) if vals else None
    return summary


def metric_dict_to_frame(metric_dict):
    rows = []
    for pert, metrics in metric_dict.items():
        row = {'perturbation': pert}
        row.update(to_serializable(metrics))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=['perturbation'])
    return pd.DataFrame(rows).sort_values('perturbation')


def resolve_device(device_arg):
    if device_arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_arg


def resolve_datasets(dataset_args):
    print(dataset_args)
    if dataset_args == ['all']:
	    return BUILTIN_DATASETS
    else:
	    dataset_args = dataset_args[0].split(",")
    return dataset_args


def resolve_gpu_ids(gpus_arg):
    if gpus_arg == 'auto':
        if not torch.cuda.is_available():
            return []
        return [str(index) for index in range(torch.cuda.device_count())]

    gpu_ids = [gpu_id.strip() for gpu_id in gpus_arg.split(',')]
    return [gpu_id for gpu_id in gpu_ids if gpu_id]


def run_dataset(args, dataset_name, repo_root):
    dataset_output = Path(args.output_root) / dataset_name
    dataset_output.mkdir(parents=True, exist_ok=True)
    run_started = time.time()
    run_started_at = utc_now()
    log_dataset_step(
        args.output_root,
        dataset_name,
        'dataset_worker_started',
        device=args.device,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
    )

    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    log_dataset_step(args.output_root, dataset_name, 'load_data_started')
    pert_data = PertData(str(data_root))
    pert_data.load(data_name=dataset_name)
    log_dataset_step(args.output_root, dataset_name, 'load_data_finished')

    log_dataset_step(args.output_root, dataset_name, 'split_started')
    pert_data.prepare_split(
        split='single',
        seed=args.seed,
        combo_single_split_test_set_fraction=args.test_fraction,
    )
    save_split_genes(dataset_output / 'split_genes.json', pert_data.set2conditions)
    split_counts = {
        split_name: len(conditions)
        for split_name, conditions in pert_data.set2conditions.items()
    }
    log_dataset_step(args.output_root, dataset_name, 'split_finished', split_counts=split_counts)

    log_dataset_step(args.output_root, dataset_name, 'dataloader_started')
    pert_data.get_dataloader(
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
    )
    log_dataset_step(args.output_root, dataset_name, 'dataloader_finished')

    log_dataset_step(args.output_root, dataset_name, 'model_initialize_started')
    model = GEARS(pert_data, device=args.device)
    model.model_initialize(
        hidden_size=args.hidden_size,
        num_go_gnn_layers=args.num_go_gnn_layers,
        num_gene_gnn_layers=args.num_gene_gnn_layers,
        decoder_hidden_size=args.decoder_hidden_size,
        num_similar_genes_go_graph=args.num_similar_genes_go_graph,
        num_similar_genes_co_express_graph=args.num_similar_genes_co_express_graph,
        coexpress_threshold=args.coexpress_threshold,
        uncertainty=args.uncertainty,
        uncertainty_reg=args.uncertainty_reg,
        direction_lambda=args.direction_lambda,
    )
    log_dataset_step(args.output_root, dataset_name, 'model_initialize_finished')

    log_dataset_step(args.output_root, dataset_name, 'training_started', epochs=args.epochs)
    model.train(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    model.save_model(str(dataset_output / 'model'))
    log_dataset_step(args.output_root, dataset_name, 'training_finished')

    log_dataset_step(args.output_root, dataset_name, 'evaluation_started')
    test_res = evaluate(
        model.dataloader['test_loader'],
        model.best_model,
        model.config['uncertainty'],
        model.device,
    )
    overall_metrics, per_pert_metrics = compute_metrics(test_res)
    deeper_metrics = deeper_analysis(pert_data.adata, test_res)
    non_dropout_metrics = non_dropout_analysis(pert_data.adata, test_res)
    distribution_metrics = distribution_distance_analysis(pert_data.adata, test_res)
    log_dataset_step(args.output_root, dataset_name, 'evaluation_finished')

    metric_dict_to_frame(per_pert_metrics).to_csv(dataset_output / 'per_pert_metrics.csv', index=False)
    metric_dict_to_frame(deeper_metrics).to_csv(dataset_output / 'per_pert_deeper_metrics.csv', index=False)
    metric_dict_to_frame(non_dropout_metrics).to_csv(dataset_output / 'per_pert_non_dropout_metrics.csv', index=False)
    metric_dict_to_frame(distribution_metrics).to_csv(dataset_output / 'per_pert_distribution_metrics.csv', index=False)

    summary = {
        'dataset': dataset_name,
        'device': args.device,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'split': 'single',
        'seed': args.seed,
        'test_fraction': args.test_fraction,
        'started_at': run_started_at,
        'finished_at': utc_now(),
        'elapsed_seconds': round(time.time() - run_started, 3),
        'overall_metrics': overall_metrics,
        'distribution_metrics_mean': aggregate_metric_dict(distribution_metrics),
        'deeper_metrics_mean': aggregate_metric_dict(deeper_metrics),
        'non_dropout_metrics_mean': aggregate_metric_dict(non_dropout_metrics),
    }
    write_json(dataset_output / 'summary.json', summary)
    log_dataset_step(
        args.output_root,
        dataset_name,
        'dataset_worker_finished',
        elapsed_seconds=summary['elapsed_seconds'],
        summary_path=str(dataset_output / 'summary.json'),
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run GEARS unseen single-gene benchmark datasets and save metrics locally.'
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['all'],
        help='Datasets to run. Use "all" for built-in datasets.',
    )
    parser.add_argument('--output-root', default='benchmark_runs/single_gene')
    parser.add_argument('--data-root', default='benchmark_runs/cache/data')
    parser.add_argument('--cache-root', default='benchmark_runs/cache/runtime')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--test-fraction', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--test-batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--hidden-size', type=int, default=64)
    parser.add_argument('--num-go-gnn-layers', type=int, default=1)
    parser.add_argument('--num-gene-gnn-layers', type=int, default=1)
    parser.add_argument('--decoder-hidden-size', type=int, default=16)
    parser.add_argument('--num-similar-genes-go-graph', type=int, default=20)
    parser.add_argument('--num-similar-genes-co-express-graph', type=int, default=20)
    parser.add_argument('--coexpress-threshold', type=float, default=0.4)
    parser.add_argument('--uncertainty', action='store_true')
    parser.add_argument('--uncertainty-reg', type=float, default=1.0)
    parser.add_argument('--direction-lambda', type=float, default=1e-1)
    parser.add_argument('--device', default='auto')
    parser.add_argument(
        '--gpus',
        default='auto',
        help='Comma-separated GPU ids for parallel runs, or "auto" to use all visible GPUs.',
    )
    parser.add_argument(
        '--max-parallel',
        type=int,
        default=None,
        help='Maximum concurrent dataset jobs. Defaults to the number of selected GPUs.',
    )
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Disable subprocess scheduling and run datasets one at a time.',
    )
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    parser.add_argument('--worker-dataset', default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def build_worker_command(args, dataset_name):
    worker_cache_root = Path(args.cache_root) / dataset_name
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        '--worker-dataset',
        dataset_name,
        '--output-root',
        str(args.output_root),
        '--data-root',
        str(args.data_root),
        '--cache-root',
        str(worker_cache_root),
        '--seed',
        str(args.seed),
        '--test-fraction',
        str(args.test_fraction),
        '--batch-size',
        str(args.batch_size),
        '--test-batch-size',
        str(args.test_batch_size),
        '--epochs',
        str(args.epochs),
        '--lr',
        str(args.lr),
        '--weight-decay',
        str(args.weight_decay),
        '--hidden-size',
        str(args.hidden_size),
        '--num-go-gnn-layers',
        str(args.num_go_gnn_layers),
        '--num-gene-gnn-layers',
        str(args.num_gene_gnn_layers),
        '--decoder-hidden-size',
        str(args.decoder_hidden_size),
        '--num-similar-genes-go-graph',
        str(args.num_similar_genes_go_graph),
        '--num-similar-genes-co-express-graph',
        str(args.num_similar_genes_co_express_graph),
        '--coexpress-threshold',
        str(args.coexpress_threshold),
        '--uncertainty-reg',
        str(args.uncertainty_reg),
        '--direction-lambda',
        str(args.direction_lambda),
        '--device',
        'cuda',
    ]
    if args.uncertainty:
        command.append('--uncertainty')
    return command


def write_status(output_root, run_id, statuses):
    rows = []
    for dataset_name, status in statuses.items():
        row = {'dataset': dataset_name}
        row.update(status)
        rows.append(row)

    write_json(Path(output_root) / 'benchmark_status.json', {
        'run_id': run_id,
        'updated_at': utc_now(),
        'datasets': rows,
    })
    pd.DataFrame(rows).sort_values('dataset').to_csv(
        Path(output_root) / 'benchmark_status.csv',
        index=False,
    )


def run_parallel_datasets(args, datasets, repo_root):
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    tracker_path = output_root / 'run_events.jsonl'
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_root = output_root / 'logs' / run_id
    log_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = resolve_gpu_ids(args.gpus)
    if not gpu_ids:
        raise RuntimeError('No CUDA GPUs are available for parallel execution.')

    max_parallel = args.max_parallel if args.max_parallel is not None else len(gpu_ids)
    max_parallel = max(1, min(max_parallel, len(gpu_ids), len(datasets)))

    statuses = {
        dataset_name: {
            'status': 'pending',
            'gpu': None,
            'pid': None,
            'started_at': None,
            'finished_at': None,
            'elapsed_seconds': None,
            'returncode': None,
            'log_path': str(log_root / f'{dataset_name}.log'),
        }
        for dataset_name in datasets
    }
    write_status(output_root, run_id, statuses)
    log_event(
        tracker_path,
        'run_started',
        run_id=run_id,
        datasets=','.join(datasets),
        gpus=','.join(gpu_ids),
        max_parallel=max_parallel,
    )

    pending = list(datasets)
    active = []
    free_gpus = gpu_ids[:max_parallel]
    summaries = []

    while pending or active:
        while pending and free_gpus and len(active) < max_parallel:
            dataset_name = pending.pop(0)
            gpu_id = free_gpus.pop(0)
            log_path = log_root / f'{dataset_name}.log'
            log_handle = log_path.open('w')
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = gpu_id
            env['PYTHONUNBUFFERED'] = '1'
            command = build_worker_command(args, dataset_name)
            started = time.time()
            process = subprocess.Popen(
                command,
                cwd=str(repo_root),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            statuses[dataset_name].update({
                'status': 'running',
                'gpu': gpu_id,
                'pid': process.pid,
                'started_at': utc_now(),
            })
            write_status(output_root, run_id, statuses)
            log_event(
                tracker_path,
                'dataset_started',
                run_id=run_id,
                dataset=dataset_name,
                gpu=gpu_id,
                pid=process.pid,
                log_path=str(log_path),
            )
            active.append({
                'dataset': dataset_name,
                'gpu': gpu_id,
                'process': process,
                'log_handle': log_handle,
                'started': started,
            })

        still_active = []
        for job in active:
            returncode = job['process'].poll()
            if returncode is None:
                still_active.append(job)
                continue

            dataset_name = job['dataset']
            elapsed_seconds = round(time.time() - job['started'], 3)
            job['log_handle'].close()
            free_gpus.append(job['gpu'])
            summary_path = output_root / dataset_name / 'summary.json'
            status = 'completed' if returncode == 0 else 'failed'
            statuses[dataset_name].update({
                'status': status,
                'finished_at': utc_now(),
                'elapsed_seconds': elapsed_seconds,
                'returncode': returncode,
            })
            if returncode == 0 and summary_path.exists():
                with summary_path.open() as handle:
                    summaries.append(json.load(handle))
            write_status(output_root, run_id, statuses)
            log_event(
                tracker_path,
                f'dataset_{status}',
                run_id=run_id,
                dataset=dataset_name,
                gpu=job['gpu'],
                returncode=returncode,
                elapsed_seconds=elapsed_seconds,
                log_path=statuses[dataset_name]['log_path'],
            )

        active = still_active
        if pending or active:
            time.sleep(args.poll_seconds)

    write_json(output_root / 'benchmark_summary.json', summaries)
    failed = [name for name, status in statuses.items() if status['status'] != 'completed']
    log_event(
        tracker_path,
        'run_finished',
        run_id=run_id,
        completed=len(datasets) - len(failed),
        failed=len(failed),
    )
    if failed:
        raise RuntimeError(f'Failed datasets: {", ".join(failed)}')
    return summaries


def main():
    args = parse_args()
    repo_root = Path.cwd()
    ensure_local_runtime_paths(repo_root, args.cache_root)
    args.device = resolve_device(args.device)

    if args.worker_dataset is not None:
        summary = run_dataset(args, args.worker_dataset, repo_root)
        write_json(Path(args.output_root) / args.worker_dataset / 'summary.json', summary)
        return

    datasets = resolve_datasets(args.datasets)

    if not args.sequential and args.device.startswith('cuda') and len(datasets) > 1:
        run_parallel_datasets(args, datasets, repo_root)
        return

    run_summaries = []
    for dataset_name in datasets:
        summary = run_dataset(args, dataset_name, repo_root)
        run_summaries.append(summary)

    write_json(Path(args.output_root) / 'benchmark_summary.json', run_summaries)


if __name__ == '__main__':
    main()
