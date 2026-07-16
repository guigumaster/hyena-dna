#!/usr/bin/env python
"""
HyenaDNA Benchmark Script - v9: Fixed training with SAM + VAT + Mixup + SWA

Key fixes over v8:
1. Fixed loss display bug (CE/VAT were multiplied by grad_accum_steps)
2. Reduced label smoothing from 0.1 to 0.01
3. Reduced VAT weight from 0.2 to 0.05
4. Added VAT weight warmup
5. Fixed SAM second step to include mixup loss
6. Simplified mixup
7. Better LR: backbone=lr*0.8, head=lr*3.0
8. Removed gradient centralization (causes instability)
"""

import os, sys, json, argparse, time, traceback, gc, tempfile, shutil, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.resolve()
_TMP_DIR = str(_PROJECT_ROOT / 'tmp')
os.makedirs(_TMP_DIR, exist_ok=True)
os.environ['TMPDIR'] = _TMP_DIR
os.environ['TEMP'] = _TMP_DIR
os.environ['TMP'] = _TMP_DIR
tempfile.tempdir = _TMP_DIR
torch.multiprocessing.set_sharing_strategy('file_system')
for f in Path(_TMP_DIR).glob('torch_*'):
    try:
        if f.is_file(): f.unlink()
    except OSError:
        pass
print(f"[Init] TMPDIR set to {_TMP_DIR}")

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


# ============================================================================
# SAM Optimizer
# ============================================================================
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_opt_cls, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_opt = base_opt_cls(self.param_groups, **kwargs)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        gn = self._grad_norm()
        for g in self.param_groups:
            s = g["rho"] / (gn + 1e-12)
            for p in g["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                ew = (torch.pow(p, 2) if g.get("adaptive", False) else 1.0) * p.grad * s.to(p.device)
                p.add_(ew)
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_opt.step()
        if zero_grad: self.zero_grad()

    def _grad_norm(self):
        d = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([
            ((torch.abs(p) if g.get("adaptive", False) else 1.0) * p.grad).norm(p=2).to(d)
            for g in self.param_groups for p in g["params"] if p.grad is not None
        ]), p=2)


# ============================================================================
# VAT Loss
# ============================================================================
def compute_vat_loss(model, input_ids, logits, eps=1.0, xi=1e-6, n_power_iterations=1):
    embed = model.backbone.backbone.embeddings.word_embeddings
    with torch.no_grad():
        clean = embed(input_ids)
    d = torch.randn_like(clean)
    d = F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)
    for _ in range(n_power_iterations):
        d.requires_grad_()
        pe = clean + xi * F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)
        h = model.backbone.forward_with_embeds(pe)
        if model.use_res_dropout and model.training:
            h = model.res_dropout(h)
        p = model.attention_pool(h)
        p = model.norm(p)
        pl = model.classifier(p)
        kl = F.kl_div(F.log_softmax(pl, dim=-1), F.softmax(logits.detach(), dim=-1), reduction='batchmean')
        g = torch.autograd.grad(kl, d, retain_graph=False, create_graph=False)[0]
        d = F.normalize(g.detach().view(g.size(0), -1), p=2, dim=1).view_as(g)
    d = eps * F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)
    pe = clean + d
    with torch.no_grad():
        h = model.backbone.forward_with_embeds(pe)
        if model.use_res_dropout:
            h = model.res_dropout(h)
        p = model.attention_pool(h)
        p = model.norm(p)
        pl = model.classifier(p)
    return F.kl_div(F.log_softmax(pl, dim=-1), F.softmax(logits.detach(), dim=-1), reduction='batchmean')


# ============================================================================
# Mixup Augmentation
# ============================================================================
def mixup_embeddings(embeddings, targets, alpha=0.3):
    if alpha <= 0:
        return embeddings, targets, targets, 1.0
    batch_size = embeddings.size(0)
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)
    index = torch.randperm(batch_size, device=embeddings.device)
    mixed = lam * embeddings + (1 - lam) * embeddings[index]
    return mixed, targets, targets[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# SWA
# ============================================================================
class SWA:
    def __init__(self, model, start_epoch=50, decay=0.999):
        self.model = model
        self.start_epoch = start_epoch
        self.decay = decay
        self.avg_weights = None
        self.n_avg = 0

    def update(self, epoch):
        if epoch < self.start_epoch:
            return
        if self.avg_weights is None:
            self.avg_weights = {k: v.data.clone().cpu() for k, v in self.model.state_dict().items()}
            self.n_avg = 1
        else:
            sd = self.model.state_dict()
            for k in self.avg_weights:
                self.avg_weights[k] = self.decay * self.avg_weights[k] + (1 - self.decay) * sd[k].cpu()
            self.n_avg += 1

    def swap(self):
        if self.avg_weights is None:
            return
        sd = self.model.state_dict()
        for k in sd:
            sd[k].data.copy_(self.avg_weights[k].to(sd[k].device))


DATASETS = [{'name': 'human_enhancers_cohn', 'max_length': 500, 'classes': 2},
            {'name': 'human_nontata_promoters', 'max_length': 300, 'classes': 2}]


class AttentionPooling(nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dm, dm//2), nn.Tanh(), nn.Linear(dm//2, 1))
        for m in self.attn:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        w = F.softmax(self.attn(x), dim=1)
        return (w * x).sum(dim=1)


class SeqCls(nn.Module):
    def __init__(self, backbone, dm, ncls, dropout=0.3, use_res_dropout=True):
        super().__init__()
        self.backbone = backbone
        self.use_res_dropout = use_res_dropout
        if use_res_dropout:
            self.res_dropout = nn.Dropout(0.15)
        self.attention_pool = AttentionPooling(dm)
        self.norm = nn.LayerNorm(dm)
        self.classifier = nn.Sequential(
            nn.Linear(dm, dm), nn.LayerNorm(dm), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dm, ncls)
        )
        self._init_w()

    def _init_w(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.weight is not None: nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None: nn.init.ones_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x, return_embeds=False):
        h = self.backbone(x)
        if self.use_res_dropout and self.training:
            h = self.res_dropout(h)
        logits = self.classifier(self.norm(self.attention_pool(h)))
        if return_embeds:
            return logits, h
        return logits


class LSCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.01):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        with torch.no_grad():
            st = torch.full_like(pred, self.smoothing / (n - 1))
            st.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -(st * F.log_softmax(pred, dim=1)).sum(dim=1).mean()


class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best = None
        self.early_stop = False
        self.best_epoch = 0
        self.mode = mode

    def __call__(self, score, epoch):
        if self.best is None:
            self.best = score
            self.best_epoch = epoch
            self.counter = 0
        elif (self.mode == 'max' and score < self.best + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best = score
            self.best_epoch = epoch
            self.counter = 0
        return self.early_stop


def load_weights(model, path, device='cuda'):
    sd = torch.load(path, map_location=device, weights_only=False)['state_dict']
    msd = {}
    for k, v in sd.items():
        if k.startswith('model.'):
            k = k[6:]
        if 'backbone' in k or 'embeddings' in k or 'layers' in k:
            msd[k] = v
    m, u = model.load_state_dict(msd, strict=False)
    print(f"Loaded. Missing: {len(m)}, Unexpected: {len(u)}")
    return model


def mask_aug(sids, p=0.03, mid=6):
    if sids.is_floating_point():
        return sids
    m = torch.rand_like(sids.float()) < p
    m = m & ~(sids < 7)
    s = sids.clone()
    s[m] = mid
    return s


def compute_loss(model, sid, tg, criterion, use_vat, vw, ve, vx, use_mixup, ma, embed_layer):
    """Compute combined loss: CE + Mixup + VAT."""
    logits, hidden_states = model(sid, return_embeds=True)

    if use_mixup and ma > 0 and model.training:
        with torch.no_grad():
            embeddings = embed_layer(sid)
            mixed_emb, y_a, y_b, lam = mixup_embeddings(embeddings, tg, alpha=ma)
        mixed_h = model.backbone.forward_with_embeds(mixed_emb)
        if model.use_res_dropout and model.training:
            mixed_h = model.res_dropout(mixed_h)
        mixed_p = model.attention_pool(mixed_h)
        mixed_p = model.norm(mixed_p)
        mixed_lg = model.classifier(mixed_p)
        mixup_l = mixup_criterion(criterion, mixed_lg, y_a, y_b, lam)
        ce = 0.7 * criterion(logits, tg) + 0.3 * mixup_l
    else:
        ce = criterion(logits, tg)

    vl = torch.tensor(0.0, device=sid.device)
    if use_vat and vw > 0 and model.training:
        vl = compute_vat_loss(model, sid, logits.detach(), eps=ve, xi=vx)

    total = ce + vw * vl
    return total, ce, vl, logits


def train_epoch(model, loader, opt, sched, device, criterion,
                ga=4, gn=1.0, use_amp=True, mp=0.03, use_sam=True,
                use_vat=True, sr=0.05, ve=1.0, vx=1e-6, vw=0.05,
                use_mixup=True, ma=0.3):
    """
    Train for one epoch.
    Fixed: loss display is correct (no * grad_accum_steps).
    Fixed: SAM second step uses same loss as first step.
    """
    model.train()
    tl = tc = tv = 0.0
    cr = tt = 0
    sam_opt = opt if isinstance(opt, SAM) else None
    bo = opt.base_opt if isinstance(opt, SAM) else opt
    bo.zero_grad()
    nb = len(loader)
    if nb == 0:
        return 0.0, 0.0, 0.0, 0.0

    embed_layer = model.backbone.backbone.embeddings.word_embeddings

    for i, (sid, tg) in enumerate(loader):
        sid = sid.to(device, non_blocking=True)
        tg = tg.squeeze().to(device, non_blocking=True)
        sid = mask_aug(sid, p=mp)

        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, ce, vl, logits = compute_loss(
                model, sid, tg, criterion,
                use_vat, vw, ve, vx,
                use_mixup, ma, embed_layer
            )
            loss = loss / ga

        loss.backward()

        if (i + 1) % ga == 0:
            if use_sam and sam_opt is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gn)
                sam_opt.first_step(zero_grad=True)

                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                    loss2, _, _, _ = compute_loss(
                        model, sid, tg, criterion,
                        use_vat, vw, ve, vx,
                        use_mixup, ma, embed_layer
                    )
                    loss2 = loss2 / ga

                loss2.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gn)
                sam_opt.second_step(zero_grad=True)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gn)
                bo.step()
                bo.zero_grad()

        # FIXED: removed * ga from ce and vl accumulation
        tl += loss.item() * ga
        tc += ce.item()
        tv += vl.item()
        pr = logits.argmax(dim=1)
        cr += (pr == tg).sum().item()
        tt += tg.size(0)

    return tl / nb, tc / nb, tv / nb, cr / tt


def evaluate(model, loader, device, criterion):
    model.eval()
    tl = cr = tt = 0
    ap, at, apr = [], [], []
    with torch.no_grad():
        for sid, tg in loader:
            sid = sid.to(device, non_blocking=True)
            tg = tg.squeeze().to(device, non_blocking=True)
            lg = model(sid)
            tl += criterion(lg, tg).item()
            pr = lg.argmax(dim=1)
            pb = F.softmax(lg, dim=1)
            cr += (pr == tg).sum().item()
            tt += tg.size(0)
            ap.extend(pr.cpu().numpy())
            at.extend(tg.cpu().numpy())
            apr.extend(pb.cpu().numpy())
    acc = cr / tt
    al = tl / len(loader)
    auc = None
    if len(np.unique(at)) == 2:
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(at, np.array(apr)[:, 1])
        except:
            pass
    return al, acc, auc


def run_dataset(di, pp, dp, od, device, dropout=0.3, ls=0.01, lr=5e-4, wd=0.1,
                esp=15, use_sam=True, use_vat=True, sr=0.05, ve=1.0, vx=1e-6, vw=0.05,
                ga=4, bs=256, use_mixup=True, ma=0.3, use_swa=True,
                swa_start=50, swa_decay=0.999):
    """Run a single dataset with v9 fixes."""
    dn, ml = di['name'], di['max_length']
    eff_bs = bs * ga
    print(f"\n{'='*60}")
    print(f"Dataset: {dn}")
    print(f"  Batch Size: {bs}, Grad Accum: {ga}, Effective: {eff_bs}")
    print(f"  SAM: {use_sam}(rho={sr}), VAT: {use_vat}(weight={vw})")
    print(f"  Mixup: {use_mixup}(alpha={ma}), SWA: {use_swa}")
    print(f"  LR: {lr}, Dropout: {dropout}, Label Smoothing: {ls}")
    print(f"{'='*60}")

    tok = CharacterTokenizer(['A', 'C', 'G', 'T', 'N'], ml + 2, 'left')
    tr = GenomicBenchmarkDataset('train', ml, dn, tokenizer=tok, tokenizer_name='char',
                                 use_padding=True, add_eos=False, rc_aug=True, dest_path=dp)
    va = GenomicBenchmarkDataset('val', ml, dn, tokenizer=tok, tokenizer_name='char',
                                 use_padding=True, add_eos=False, rc_aug=False, dest_path=dp)
    te = None
    try:
        te = GenomicBenchmarkDataset('test', ml, dn, tokenizer=tok, tokenizer_name='char',
                                     use_padding=True, add_eos=False, rc_aug=False, dest_path=dp)
    except:
        pass
    print(f"Train: {len(tr)}, Val: {len(va)}")

    train_loader = DataLoader(tr, bs, True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(va, min(bs * 2, 512), False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(te, min(bs * 2, 512), False, num_workers=0, pin_memory=True) if te else None

    bb = HyenaDNAModel(256, 2, 1024, 16,
                       {'_name_': 'hyena', 'emb_dim': 5, 'filter_order': 64,
                        'local_order': 3, 'l_max': 1026, 'modulate': True, 'w': 10},
                       use_head=False, resid_dropout=0.0, embed_dropout=0.0)
    bb = load_weights(bb, pp, device).to(device)
    model = SeqCls(bb, 256, tr.d_output, dropout, True).to(device)

    hp = [p for n, p in model.named_parameters() if 'classifier' in n]
    bp = [p for n, p in model.named_parameters() if 'classifier' not in n]

    me = 100
    we = 5
    pg = [{'params': bp, 'lr': lr * 0.8, 'weight_decay': wd},
          {'params': hp, 'lr': lr * 3.0, 'weight_decay': wd * 0.5}]

    if use_sam:
        opt = SAM(pg, AdamW, rho=sr, adaptive=False, betas=(0.9, 0.999), eps=1e-8)
        ofs = opt.base_opt
    else:
        opt = AdamW(pg, betas=(0.9, 0.999), eps=1e-8)
        ofs = opt

    ws = LinearLR(ofs, 0.05, 1.0, we)
    cs = CosineAnnealingLR(ofs, max(1, me - we), lr * 0.01)
    sched = SequentialLR(ofs, [ws, cs], [we]) if we < me else ws

    crit = LSCrossEntropy(ls)
    es = EarlyStopping(esp, 0.001, 'max')

    swa = SWA(model, start_epoch=swa_start, decay=swa_decay) if use_swa else None

    best_acc = best_auc = 0.0
    res = []
    st = time.time()

    # VAT weight warmup
    vat_warmup = max(1, min(10, me // 5))

    print(f"\nTraining v9: SAM={use_sam}, VAT={use_vat}, Mixup={use_mixup}, SWA={use_swa}")
    print(f"  Effective Batch={eff_bs}, LR={lr}, Epochs={me}")

    for ep in range(1, me + 1):
        current_vw = vw * min(1.0, ep / max(1, vat_warmup))

        try:
            tr_loss, avg_ce, avg_vat, tr_acc = train_epoch(
                model, train_loader, opt, sched, device, crit,
                ga=ga, gn=1.0, use_amp=True, mp=0.03,
                use_sam=use_sam, use_vat=use_vat, sr=sr, ve=ve, vx=vx, vw=current_vw,
                use_mixup=use_mixup, ma=ma)
        except RuntimeError as e:
            if 'No space' in str(e) or 'CUDA out of memory' in str(e):
                torch.cuda.empty_cache()
                gc.collect()
                bs2 = max(32, bs // 2)
                train_loader = DataLoader(tr, bs2, True, num_workers=0, pin_memory=True, drop_last=True)
                tr_loss, avg_ce, avg_vat, tr_acc = train_epoch(
                    model, train_loader, opt, sched, device, crit,
                    ga=ga, gn=1.0, use_amp=True, mp=0.03,
                    use_sam=use_sam, use_vat=use_vat, sr=sr, ve=ve, vx=vx, vw=current_vw,
                    use_mixup=use_mixup, ma=ma)
            else:
                raise e

        val_loss, val_acc, val_auc = evaluate(model, val_loader, device, crit)
        sched.step()

        if swa is not None:
            swa.update(ep)

        lr_now = ofs.param_groups[0]['lr']
        auc_s = f", AUC={val_auc:.4f}" if val_auc else ""
        print(f"Epoch {ep}: CE={avg_ce:.4f} VAT={avg_vat:.4f} "
              f"Train Acc={tr_acc*100:.2f}%, "
              f"Val Acc={val_acc*100:.2f}%{auc_s} | LR={lr_now:.2e} (VAT weight={current_vw:.4f})")

        res.append({'epoch': ep, 'train_loss': tr_loss, 'train_ce': avg_ce,
                    'train_vat': avg_vat, 'train_acc': tr_acc,
                    'val_loss': val_loss, 'val_acc': val_acc, 'val_auc': val_auc, 'lr': lr_now})

        if val_acc > best_acc:
            best_acc = val_acc
            best_auc = val_auc
            torch.save({'epoch': ep, 'model_state_dict': model.state_dict(),
                        'val_acc': val_acc, 'val_auc': val_auc},
                       os.path.join(od, f'best_model_{dn}.ckpt'))

        if es(val_acc, ep):
            print(f"Early stopping at ep {ep}, best={best_acc*100:.2f}%")
            break

        if ep % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # Apply SWA
    if swa is not None and swa.avg_weights is not None:
        print(f"\nApplying SWA (averaged over {swa.n_avg} updates)...")
        swa.swap()
        val_loss_swa, val_acc_swa, val_auc_swa = evaluate(model, val_loader, device, crit)
        print(f"SWA: Val Loss={val_loss_swa:.4f}, Acc={val_acc_swa*100:.2f}%")
        if val_auc_swa is not None:
            print(f"SWA: AUC={val_auc_swa:.4f}")
        if val_acc_swa > best_acc:
            print(f"SWA improves: {best_acc*100:.2f}% -> {val_acc_swa*100:.2f}%")
            best_acc = val_acc_swa
            best_auc = val_auc_swa

    test_acc = test_auc = None
    if test_loader:
        _, test_acc, test_auc = evaluate(model, test_loader, device, crit)

    return {'dataset': dn, 'best_val_acc': best_acc, 'best_val_auc': best_auc,
            'test_acc': test_acc, 'test_auc': test_auc,
            'epochs_trained': ep, 'early_stop': es.early_stop, 'results': res}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pretrained_path', type=str, default=None)
    p.add_argument('--data_path', type=str, default=None)
    p.add_argument('--output_dir', type=str, default=None)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--label_smoothing', type=float, default=0.01)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=0.1)
    p.add_argument('--early_stop_patience', type=int, default=15)
    p.add_argument('--gpu_id', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--use_sam', action='store_true', default=True)
    p.add_argument('--no_sam', action='store_false', dest='use_sam')
    p.add_argument('--sam_rho', type=float, default=0.05)
    p.add_argument('--use_vat', action='store_true', default=True)
    p.add_argument('--no_vat', action='store_false', dest='use_vat')
    p.add_argument('--vat_eps', type=float, default=1.0)
    p.add_argument('--vat_xi', type=float, default=1e-6)
    p.add_argument('--vat_weight', type=float, default=0.05)
    p.add_argument('--grad_accum_steps', type=int, default=4)
    p.add_argument('--use_mixup', action='store_true', default=True)
    p.add_argument('--no_mixup', action='store_false', dest='use_mixup')
    p.add_argument('--mixup_alpha', type=float, default=0.3)
    p.add_argument('--use_swa', action='store_true', default=True)
    p.add_argument('--no_swa', action='store_false', dest='use_swa')
    p.add_argument('--swa_start', type=int, default=50)
    return p.parse_args()


def select_gpu():
    import subprocess
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,memory.total',
                           '--format=csv,noheader,nounits'],
                          capture_output=True, text=True, timeout=10)
        best = None
        bf = -1
        for line in r.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                idx, free = int(parts[0]), int(parts[1])
                if free > bf:
                    bf, best = free, idx
        return best
    except:
        return 0


def check_ds(name, dp):
    from genomic_benchmarks.data_check import is_downloaded
    try:
        return is_downloaded(name, cache_path=dp)
    except:
        return os.path.isdir(os.path.join(dp, name))


def main():
    args = parse_args()

    if args.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    else:
        g = select_gpu()
        if g is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(g)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"Mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

    root = Path(__file__).parent.resolve()
    pp = args.pretrained_path or str(root / 'models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt')
    dp = args.data_path or str(root / 'data/genomic_benchmark')
    od = args.output_dir or str(root / 'checkpoints')
    os.makedirs(od, exist_ok=True)

    avail = [d for d in DATASETS if check_ds(d['name'], dp)]
    if not avail:
        print("No datasets!")
        sys.exit(1)

    all_res = []
    rp = os.path.join(od, 'benchmark_results.json')

    print(f"\n{'='*70}")
    print(f"HyenaDNA Benchmark v9 (Fixed)")
    print(f"  SAM: {args.use_sam}, rho={args.sam_rho}")
    print(f"  VAT: {args.use_vat}, eps={args.vat_eps}, weight={args.vat_weight}")
    print(f"  Mixup: {args.use_mixup}, alpha={args.mixup_alpha}")
    print(f"  SWA: {args.use_swa}, start={args.swa_start}")
    print(f"  Batch Size: {args.batch_size}, Grad Accum: {args.grad_accum_steps}, "
          f"Effective: {args.batch_size * args.grad_accum_steps}")
    print(f"  LR: {args.lr}, Dropout: {args.dropout}, Label Smoothing: {args.label_smoothing}")
    print(f"{'='*70}\n")

    for di in avail:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r = run_dataset(di, pp, dp, od, device,
                        dropout=args.dropout, ls=args.label_smoothing,
                        lr=args.lr, wd=args.weight_decay,
                        esp=args.early_stop_patience,
                        use_sam=args.use_sam, use_vat=args.use_vat,
                        sr=args.sam_rho, ve=args.vat_eps, vx=args.vat_xi,
                        vw=args.vat_weight, ga=args.grad_accum_steps,
                        bs=args.batch_size, use_mixup=args.use_mixup,
                        ma=args.mixup_alpha,
                        use_swa=args.use_swa, swa_start=args.swa_start)
        all_res.append(r)
        with open(rp, 'w') as f:
            json.dump(all_res, f, indent=2)

    print(f"\n{'='*70}")
    print(f"BENCHMARK SUMMARY (v9)")
    print(f"{'='*70}")
    for r in all_res:
        s = f"  {r['dataset']}: Best Val Acc={r['best_val_acc']*100:.2f}%"
        if r.get('test_acc'):
            s += f", Test Acc={r['test_acc']*100:.2f}%"
        if r.get('best_val_auc'):
            s += f", AUC={r['best_val_auc']:.4f}"
        print(s)
    print(f"\nResults saved to: {rp}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()