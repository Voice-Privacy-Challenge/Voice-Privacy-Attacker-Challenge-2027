# Semi-informed acoustic attacker only.
# CUDA_VISIBLE_DEVICES is set before PyTorch is imported.
import os
import json
import time
import shutil
import itertools
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

parser = ArgumentParser()
parser.add_argument('--config', default='configs/track1/eval_post.yaml')
parser.add_argument('--overwrite', type=str, default='{}')
parser.add_argument('--force_compute', type=str, default='False')
parser.add_argument('--gpu_ids', default='0')
args = parser.parse_args()

if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
else:
    args.gpu_ids = ",".join(str(i) for i, _ in enumerate(os.environ['CUDA_VISIBLE_DEVICES'].split(",")))

import torch

from evaluation import evaluate_asv, train_asv_eval
from utils import parse_yaml, scan_checkpoint, save_yaml, setup_logger

logger = setup_logger(__name__)


def save_result_summary(out_path, asv_results, config):
    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config, out_dir / 'config.yaml')
    kept = asv_results[
        (asv_results['enrollment'] == 'anon') & (asv_results['trial'] == 'anon')
    ]
    with open(out_path, 'w') as f:
        f.write(f'---- Time: {datetime.strftime(datetime.today(), "%d-%m-%y_%H:%M")} ----\n')
        f.write('---- ASV_eval^anon results ----\n')
        f.write(kept.sort_values(by=['dataset', 'split']).to_string())
        f.write('\n')
    print(kept.sort_values(by=['dataset', 'split']).to_string(index=False))


if __name__ == '__main__':
    params = parse_yaml(Path(args.config), overrides=json.loads(args.overwrite))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    eval_data_dir = params['data_dir']
    anon_suffix = params['anon_data_suffix']
    assert eval_data_dir.exists(), f'{eval_data_dir} does not exist'

    asv_params = params['privacy']['asv']
    if 'training' in asv_params:
        model_dir = asv_params['training']['model_dir']
        train_params = asv_params['training']
        if not model_dir.exists() or train_params.get('retrain', False) is True:
            logger.info('Perform ASV training')
            start_time = time.time()
            if args.force_compute.lower() == 'true':
                shutil.rmtree(model_dir, ignore_errors=True)
            train_asv_eval(train_params=train_params, output_dir=model_dir)
            logger.info('ASV training time: %f min', (time.time() - start_time) / 60)
            model_dir = scan_checkpoint(model_dir, 'CKPT')
            shutil.copy(train_params['train_config'], model_dir)
            shutil.copy(train_params['infer_config'], model_dir)

    logger.info('Perform ASV evaluation')
    model_dir = asv_params['evaluation']['model_dir']
    results_dir = asv_params['evaluation']['results_dir']
    if args.force_compute.lower() == 'true':
        for dirpath, _, _ in os.walk(results_dir / f"{asv_params['evaluation']['distance']}_out"):
            if anon_suffix in dirpath:
                shutil.rmtree(dirpath, ignore_errors=True)
    model_dir = scan_checkpoint(model_dir, 'CKPT+') or model_dir
    # Saved embeddings are scored directly. WavLM is only needed to extract missing ones.
    if (model_dir / 'embedding_model.ckpt').is_file() and not (model_dir / 'WavLM-Large.pt').is_file():
        shutil.copy2(asv_params['training']['pretrained_wavlm_model'], model_dir)

    eval_pairs = []
    for name in asv_params['dataset_name']:
        for dataset in params['datasets']:
            if dataset['name'] != name:
                continue
            eval_pairs.extend([
                (f'{dataset["data"]}{enroll}', f'{dataset["data"]}{trial}')
                for enroll, trial in itertools.product(dataset['enrolls'], dataset['trials'])
            ])
    start_time = time.time()
    asv_results = evaluate_asv(
        eval_datasets=eval_pairs,
        eval_data_dir=eval_data_dir,
        params=asv_params,
        device=device,
        model_dir=model_dir,
        anon_data_suffix=anon_suffix,
    )
    logger.info('EER computation time: %f min', (time.time() - start_time) / 60)
    save_result_summary(params['results_summary_path'], asv_results, params)
