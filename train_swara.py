import os
import os.path as osp
import re
import sys
import yaml
import shutil
import numpy as np
import torch
import click
import warnings
warnings.simplefilter('ignore')

# load packages
import random
from munch import Munch
from torch import nn
import torch.nn.functional as F
import torchaudio
import librosa
import time

from models import *
from meldataset import build_dataloader
from utils import *
from losses import *
from optimizers import build_optimizer

from accelerate import Accelerator
from accelerate.utils import LoggerType
from accelerate import DistributedDataParallelKwargs
from torch.utils.tensorboard import SummaryWriter

import logging
from accelerate.logging import get_logger
logger = get_logger(__name__, log_level="DEBUG")

from models.style_flow import CFMLoss
from utils.ode import odeint_custom

@click.command()
@click.option('-p', '--config_path', default='Configs/config_swara.yml', type=str)
@click.option('--phase', default=1, type=int, help='Training phase: 1 (FM) or 2 (NSP)')
def main(config_path, phase):
    config = yaml.safe_load(open(config_path))

    log_dir = config['log_dir']
    if not osp.exists(log_dir): os.makedirs(log_dir, exist_ok=True)
    shutil.copy(config_path, osp.join(log_dir, osp.basename(config_path)))
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(project_dir=log_dir, split_batches=True, kwargs_handlers=[ddp_kwargs])    
    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir + "/tensorboard")

    # write logs
    file_handler = logging.FileHandler(osp.join(log_dir, f'train_phase_{phase}.log'))
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(levelname)s:%(asctime)s: %(message)s'))
    logger.logger.addHandler(file_handler)
    
    batch_size = config.get('batch_size', 10)
    device = accelerator.device
    
    epochs = config.get(f'epochs_phase_{phase}', 200)
    log_interval = config.get('log_interval', 10)
    saving_epoch = config.get('save_freq', 2)
    
    data_params = config.get('data_params', None)
    sr = config['preprocess_params'].get('sr', 24000)
    train_path = data_params['train_data']
    val_path = data_params['val_data']
    root_path = data_params['root_path']
    min_length = data_params['min_length']
    OOD_data = data_params['OOD_data']
    max_len = config.get('max_len', 200)
    
    # load data
    train_list, val_list = get_data_path_list(train_path, val_path)
    train_dataloader = build_dataloader(train_list, root_path, OOD_data=OOD_data, min_length=min_length, batch_size=batch_size, device=device)
    val_dataloader = build_dataloader(val_list, root_path, OOD_data=OOD_data, min_length=min_length, batch_size=batch_size, validation=True, device=device)
    
    with accelerator.main_process_first():
        ASR_config = config.get('ASR_config', False)
        ASR_path = config.get('ASR_path', False)
        text_aligner = load_ASR_models(ASR_path, ASR_config)
        F0_path = config.get('F0_path', False)
        pitch_extractor = load_F0_models(F0_path)
        from Utils.PLBERT.util import load_plbert
        BERT_path = config.get('PLBERT_dir', False)
        plbert = load_plbert(BERT_path)

    scheduler_params = {
        "max_lr": float(config['optimizer_params'].get('lr', 1e-4)),
        "pct_start": float(config['optimizer_params'].get('pct_start', 0.0)),
        "epochs": epochs,
        "steps_per_epoch": len(train_dataloader),
    }
    
    model_params = recursive_munch(config['model_params'])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)

    stft_loss = MultiResolutionSTFTLoss().to(device)
    gl = GeneratorLoss(model.mpd, model.msd).to(device)
    dl = DiscriminatorLoss(model.mpd, model.msd).to(device)
    cfm_loss_fn = CFMLoss().to(device)

    # Freeze/Unfreeze Logic
    if phase == 2:
        for p in model.informed_prior.parameters(): p.requires_grad = False
        for p in model.velocity_field.parameters(): p.requires_grad = False
    else:
        for p in model.nsp.parameters(): p.requires_grad = False

    for k in model:
        model[k] = accelerator.prepare(model[k])
    
    train_dataloader, val_dataloader = accelerator.prepare(train_dataloader, val_dataloader)
    
    optimizer = build_optimizer({key: model[key].parameters() for key in model if any(p.requires_grad for p in model[key].parameters())},
                                  scheduler_params_dict= {key: scheduler_params.copy() for key in model if any(p.requires_grad for p in model[key].parameters())},
                               lr=float(config['optimizer_params'].get('lr', 1e-4)))
    
    for k in optimizer.optimizers:
        optimizer.optimizers[k] = accelerator.prepare(optimizer.optimizers[k])
        optimizer.schedulers[k] = accelerator.prepare(optimizer.schedulers[k])
    
    with accelerator.main_process_first():
        if config.get('pretrained_model', '') != '':
            model, optimizer, start_epoch, iters = load_checkpoint(model, optimizer, config['pretrained_model'], load_only_params=True)
        else:
            start_epoch = 0
            iters = 0

    n_down = model.text_aligner.module.n_down if hasattr(model.text_aligner, 'module') else model.text_aligner.n_down
    
    for epoch in range(start_epoch, epochs):
        running_loss = 0
        start_time = time.time()
        _ = [model[key].train() for key in model]

        for i, batch in enumerate(train_dataloader):
            waves = batch[0]
            batch = [b.to(device) for b in batch[1:]]
            texts, input_lengths, _, _, mels, mel_input_length, _ = batch
            
            with torch.no_grad():
                mask = length_to_mask(mel_input_length // (2 ** n_down)).to(device)
                text_mask = length_to_mask(input_lengths).to(texts.device)

            ppgs, s2s_pred, s2s_attn = model.text_aligner(mels, mask, texts)
            s2s_attn = s2s_attn.transpose(-1, -2)[..., 1:].transpose(-1, -2)

            with torch.no_grad():
                attn_mask = (~mask).unsqueeze(-1).expand(mask.shape[0], mask.shape[1], text_mask.shape[-1]).float().transpose(-1, -2)
                attn_mask = attn_mask.float() * (~text_mask).unsqueeze(-1).expand(text_mask.shape[0], text_mask.shape[1], mask.shape[-1]).float()
                attn_mask = (attn_mask < 1)
                s2s_attn.masked_fill_(attn_mask, 0.0)
                mask_ST = mask_from_lens(s2s_attn, input_lengths, mel_input_length // (2 ** n_down))
                s2s_attn_mono = maximum_path(s2s_attn, mask_ST)

            # PL-BERT Encoding
            h_text, c = model.text_encoder(texts, text_mask)
            
            # Align text to mel
            asr = (h_text @ s2s_attn_mono)
            
            # Clip Sampling (GT and Style)
            # ... (Simplified stack logic) ...
            mel_len = min([int(mel_input_length.min().item() / 2 - 1), max_len // 2])
            en, gt, wav = [], [], []
            for bib in range(len(mel_input_length)):
                ml = int(mel_input_length[bib].item() / 2)
                rs = np.random.randint(0, ml - mel_len)
                en.append(asr[bib, :, rs:rs+mel_len])
                gt.append(mels[bib, :, (rs*2):((rs+mel_len)*2)])
                wav.append(torch.from_numpy(waves[bib][(rs*2)*300:((rs+mel_len)*2)*300]).to(device))
            
            en, gt, wav = torch.stack(en), torch.stack(gt).detach(), torch.stack(wav).float().detach()

            with torch.no_grad():
                F0_real, _, _ = model.pitch_extractor(gt.unsqueeze(1))
            
            # Reference style vector
            s_1 = model.style_encoder(gt.unsqueeze(1))
            
            # Flow Matching Loss
            if phase == 1:
                t = torch.rand(s_1.shape[0], device=device)
                mu_0, sigma_0 = model.informed_prior(c)
                s_0 = mu_0 + sigma_0 * torch.randn_like(mu_0)
                loss_fm = cfm_loss_fn(model.velocity_field, s_1, s_0, t, c)
                loss_nsp = 0
            else:
                # NSP Training: Freeze FM, optimize K-step reconstruction
                tau, _ = model.nsp(c)
                mu_0, sigma_0 = model.informed_prior(c)
                s_0 = mu_0 + sigma_0 * torch.randn_like(mu_0)
                s_1_pred = odeint_custom(model.velocity_field, s_0, tau, condition=c)
                loss_nsp = F.mse_loss(s_1_pred, s_1)
                loss_fm = 0

            # Decoder training
            y_rec = model.decoder(en, s_1)
            loss_mel = stft_loss(y_rec.squeeze(), wav)
            
            # Total Loss (No SLM)
            g_loss = loss_mel + loss_fm + loss_nsp
            
            optimizer.zero_grad()
            accelerator.backward(g_loss)
            for k in optimizer.optimizers: optimizer.step(k)
                
            iters += 1
            if (i+1)%log_interval == 0 and accelerator.is_main_process:
                log_print(f'Epoch {epoch+1}, Step {i+1}, Mel: {loss_mel:.5f}, FM: {loss_fm:.5f}, NSP: {loss_nsp:.5f}', logger)

if __name__=="__main__":
    main()
