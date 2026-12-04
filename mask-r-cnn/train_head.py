"""
Entraîne la tête HOI sur les features pré-calculées par cache_features.py, puis l'évalue.

Protocole :
  - split stratifié (type d'objet x interaction) train / val / test, graine fixe ;
  - à chaque epoch, évaluation sur val ; on garde l'epoch au meilleur F1 macro (méthode TP) ;
  - les résultats annoncés sont calculés une seule fois sur test, avec ces poids.

Usage (depuis la racine du repo) :
    python mask-r-cnn/train_head.py --config mask-r-cnn/configs/baseline.json
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_dl import find_matching_pair  # noqa: E402
from hoi_head import HOIHead  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_CONFIG = {
    "cache_file": "data/cache/features.pt",
    "output_dir": "mask-r-cnn/results/baseline",
    "weights_out": "model/hoi_head.pth",
    "split": [0.7, 0.15, 0.15],
    "seed": 42,
    "batch_size": 4,
    "learning_rate": 5e-4,
    "num_epochs": 100,
    "class_weights": [0.1, 0.5, 2.0],  # not concerned, using, passif
    # Régularisation et augmentation (désactivées par défaut)
    "dropout": 0.0,          # dropout dans le classifieur de la tête
    "weight_decay": 0.0,     # > 0 : AdamW avec ce weight decay (sinon Adam)
    "label_smoothing": 0.0,
    "box_jitter": 0.0,       # bruit gaussien sur les boîtes (écart-type relatif à la taille de la boîte)
    "flip_prob": 0.0,        # probabilité de flip horizontal (features RoI retournées + boîtes en miroir)
    # Informations supplémentaires (expériences A3, cache de cache_extra.py), désactivées par défaut
    "extra_cache": "data/cache/features_extra.pt",
    "use_union": False,      # features RoI de la boîte d'union de la paire
    "use_masks": False,      # masques personne / objet dans la boîte d'union
    "use_pose": False,       # keypoints de Keypoint R-CNN
}
EXTRA_KEYS = ('union_feats', 'pair_masks', 'kp', 'kp_found')
OBJECT_NAMES = {2: "velo", 41: "skate"}


# ----------------------------------------------------------------------------- données

def pair_boxes_of(rec):
    """Boîtes des paires dans le même ordre que HOIHead : paire k = (personne k // N_o, objet k % N_o)."""
    n_h, n_o = len(rec['h_boxes']), len(rec['o_boxes'])
    return torch.cat([rec['h_boxes'].repeat_interleave(n_o, dim=0), rec['o_boxes'].repeat(n_h, 1)], dim=1)


def uses_extra(config):
    return config['use_union'] or config['use_masks'] or config['use_pose']


def load_records(config):
    """Charge le cache (et le cache complémentaire si une branche A3 est activée), puis prepare()."""
    records = torch.load(os.path.join(REPO_ROOT, config['cache_file']))['records']
    if uses_extra(config):
        extra = torch.load(os.path.join(REPO_ROOT, config['extra_cache']))['records']
        assert [r['image_id'] for r in records] == [e['image_id'] for e in extra]
        records = [{**r, **{k: e[k] for k in EXTRA_KEYS}} for r, e in zip(records, extra)]
    return prepare(records)


def make_head(config):
    return HOIHead(dropout=config['dropout'], use_union=config['use_union'], use_masks=config['use_masks'],
                   use_pose=config['use_pose'], geom_only=config.get('geom_only', False))


def prepare(records):
    """Ajoute à chaque image l'indice de la paire annotée parmi les paires détectées (-1 si absente)."""
    for rec in records:
        rec['has_pairs'] = len(rec['h_boxes']) > 0 and len(rec['o_boxes']) > 0
        rec['gt_idx'] = -1
        if rec['has_pairs']:
            rec['gt_idx'] = find_matching_pair(pair_boxes_of(rec), rec['gt_boxes'][0], rec['gt_boxes'][1])
    return records


def stratified_split(records, ratios, seed):
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        groups[(rec['object_type'], rec['hoi_label'])].append(i)
    rng = random.Random(seed)
    splits = ([], [], [])
    for key in sorted(groups):
        idx = groups[key]
        rng.shuffle(idx)
        n_train = round(ratios[0] * len(idx))
        n_val = round(ratios[1] * len(idx))
        splits[0].extend(idx[:n_train])
        splits[1].extend(idx[n_train:n_train + n_val])
        splits[2].extend(idx[n_train + n_val:])
    return [[records[i] for i in s] for s in splits]


def stratified_folds(records, k, seed):
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        groups[(rec['object_type'], rec['hoi_label'])].append(i)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for key in sorted(groups):
        idx = groups[key]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def targets_of(rec):
    """Cible de chaque paire : label annoté pour la paire retrouvée, 0 (not concerned) pour les autres."""
    labels = torch.zeros(len(rec['h_boxes']) * len(rec['o_boxes']), dtype=torch.long)
    if rec['gt_idx'] != -1:
        labels[rec['gt_idx']] = rec['hoi_label']
    return labels


def augment(rec, config):
    """
    Augmentations sur les données en cache (entraînement uniquement) :
      - flip horizontal approché : on retourne les cartes de features RoI 7x7 et on met les boîtes en miroir
        (les features de la FPN ne sont qu'approximativement équivariantes au flip, mais c'est gratuit) ;
      - jitter : bruit gaussien sur les coordonnées des boîtes (ne modifie que les features géométriques).
    L'ordre des paires ne change pas, donc les cibles restent valides.
    """
    if config['flip_prob'] == 0 and config['box_jitter'] == 0:
        return rec
    if config['flip_prob'] > 0 and uses_extra(config):
        raise ValueError("flip_prob n'est pas implémenté avec les branches A3")
    rec = dict(rec)
    h_boxes, o_boxes = rec['h_boxes'].clone(), rec['o_boxes'].clone()
    if random.random() < config['flip_prob']:
        rec['h_feats'] = rec['h_feats'].flip(-1)
        rec['o_feats'] = rec['o_feats'].flip(-1)
        h_boxes[:, [0, 2]] = 1 - h_boxes[:, [2, 0]]
        o_boxes[:, [0, 2]] = 1 - o_boxes[:, [2, 0]]
    if config['box_jitter'] > 0:
        for boxes in (h_boxes, o_boxes):
            size = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)
            boxes += torch.randn_like(boxes) * config['box_jitter'] * size
    rec['h_boxes'], rec['o_boxes'] = h_boxes, o_boxes
    return rec


def head_forward(head, rec):
    extra = {k: (rec[k].float() if rec[k].is_floating_point() else rec[k]) for k in EXTRA_KEYS if k in rec}
    logits, _ = head(rec['h_feats'].float(), rec['o_feats'].float(), rec['h_boxes'], rec['o_boxes'], extra)
    return logits


# ----------------------------------------------------------------------------- évaluation

@torch.no_grad()
def evaluate(head, records, criterion=None):
    """
    Deux méthodes, comme dans le rapport de 2025, mais en comptant toutes les images :
      - BP (bonne paire) : on regarde la classe prédite pour la paire annotée ;
      - TP (toutes paires) : le modèle choisit lui-même la paire principale (max des probas
        using/passif) ; la prédiction n'est correcte que si c'est la paire annotée et que la classe est juste.
    Si Mask R-CNN n'a pas détecté la paire annotée, la prédiction vaut 0 (not concerned) : c'est une erreur.
    """
    return metrics_from(predict_records(head, records, criterion))


@torch.no_grad()
def predict_records(head, records, criterion=None):
    """Prédictions BP et TP de chaque image (cf. evaluate), et loss moyenne si criterion est donné."""
    head.eval()
    y_true, pred_bp, pred_tp, obj = [], [], [], []
    losses = []
    for rec in records:
        y_true.append(rec['hoi_label'])
        obj.append(rec['object_type'])
        if not rec['has_pairs']:
            pred_bp.append(0)
            pred_tp.append(0)
            continue
        logits = head_forward(head, rec)
        if criterion is not None:
            losses.append(criterion(logits, targets_of(rec)).item())
        probs = torch.softmax(logits, dim=1)
        main_idx = probs[:, 1:].max(dim=1).values.argmax().item()
        pred_bp.append(probs[rec['gt_idx']].argmax().item() if rec['gt_idx'] != -1 else 0)
        pred_tp.append(probs[main_idx].argmax().item() if main_idx == rec['gt_idx'] else 0)

    return {'image_id': [r['image_id'] for r in records], 'y_true': y_true, 'obj': obj,
            'pred_bp': pred_bp, 'pred_tp': pred_tp, 'found': [r['gt_idx'] != -1 for r in records],
            'losses': losses}


def metrics_from(p):
    """Métriques BP / TP à partir des prédictions de predict_records (éventuellement concaténées)."""
    y_true, obj = np.array(p['y_true']), np.array(p['obj'])
    pred_bp, pred_tp = p['pred_bp'], p['pred_tp']
    out = {'n_images': len(y_true), 'paire_detectee': float(np.mean(p['found']))}
    if p['losses']:
        out['loss'] = float(np.mean(p['losses']))
    for name, pred in (('BP', np.array(pred_bp)), ('TP', np.array(pred_tp))):
        for subset, mask in (('global', np.ones_like(obj, dtype=bool)), ('velo', obj == 2), ('skate', obj == 41)):
            out[f'{name}_acc_{subset}'] = float((pred[mask] == y_true[mask]).mean())
            out[f'{name}_f1_{subset}'] = float(f1_score(y_true[mask], pred[mask], labels=[1, 2],
                                                         average='macro', zero_division=0))
        out[f'{name}_cm'] = {s: confusion_matrix(y_true[m], pred[m], labels=[0, 1, 2])[1:].tolist()
                             for s, m in (('global', np.ones_like(obj, dtype=bool)), ('velo', obj == 2),
                                          ('skate', obj == 41))}
    return out


def plot_confusions(metrics, method, path, title_suffix=""):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, subset in zip(axes, ('global', 'velo', 'skate')):
        cm = np.array(metrics[f'{method}_cm'][subset])
        ax.imshow(cm, cmap='Blues')
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha='center', va='center', color='white' if v > cm.max() / 2 else 'black')
        ax.set_xticks(range(3), ['non trouvée /\nnot concerned', 'using', 'passif'])
        ax.set_yticks(range(2), ['using', 'passif'])
        ax.set_xlabel('Prédit')
        ax.set_ylabel('Annoté')
        ax.set_title(f"{subset} — acc {metrics[f'{method}_acc_{subset}']:.1%}, "
                     f"F1 {metrics[f'{method}_f1_{subset}']:.2f}")
    fig.suptitle(f"Matrices de confusion {method}{title_suffix}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- entraînement

def fit(train, val, config, verbose=True, targets_fn=None, eval_fn=None, select="TP_f1_global",
        log_prefixes=('BP_acc', 'TP_acc', 'BP_f1', 'TP_f1')):
    """
    Entraîne une tête HOI sur `train` et garde les poids de l'epoch au meilleur `select` sur `val`
    (F1 macro TP par défaut). targets_fn / eval_fn : cibles et évaluation (par défaut celles du dataset v1).
    Renvoie (tête avec les meilleurs poids, métriques val de la meilleure epoch, historique par epoch).
    """
    targets_fn = targets_fn or targets_of
    eval_fn = eval_fn or evaluate
    head = make_head(config)
    if config['weight_decay'] > 0:
        optimizer = torch.optim.AdamW(head.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    else:
        optimizer = torch.optim.Adam(head.parameters(), lr=config['learning_rate'])
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(config['class_weights']),
                                          label_smoothing=config['label_smoothing'])
    # la validation utilise toujours la loss pondérée sans lissage, pour rester comparable entre variantes
    val_criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(config['class_weights']))
    trainable = [r for r in train if r['has_pairs']]

    history, best, best_state = [], None, None
    for epoch in range(config['num_epochs']):
        start = time.time()
        head.train()
        random.shuffle(trainable)
        train_losses = []
        for b in range(0, len(trainable), config['batch_size']):
            batch = trainable[b:b + config['batch_size']]
            logits = torch.cat([head_forward(head, augment(r, config)) for r in batch])
            labels = torch.cat([targets_fn(r) for r in batch])
            if (labels == -100).all():  # que des relations ignorées (incertain) : rien à apprendre
                continue
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        m = eval_fn(head, val, val_criterion)
        row = {'epoch': epoch, 'train_loss': float(np.mean(train_losses)), 'val_loss': m['loss'],
               **{k: v for k, v in m.items() if k.startswith(log_prefixes)},
               'epoch_time': time.time() - start}
        history.append(row)
        if best is None or m[select] > best[select]:
            best = {'epoch': epoch, **m}
            best_state = copy.deepcopy(head.state_dict())
        if verbose and (epoch % 10 == 0 or epoch == config['num_epochs'] - 1):
            print(f"epoch {epoch:3d}  train {row['train_loss']:.3f}  val {row['val_loss']:.3f}  "
                  f"{select} {m[select]:.3f}  ({row['epoch_time']:.1f}s)", flush=True)

    head.load_state_dict(best_state)
    return head, best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="fichier JSON qui surcharge DEFAULT_CONFIG")
    args = parser.parse_args()

    config = dict(DEFAULT_CONFIG)
    if args.config:
        with open(args.config) as f:
            config.update(json.load(f))
    path = lambda p: os.path.join(REPO_ROOT, p)  # noqa: E731
    os.makedirs(path(config['output_dir']), exist_ok=True)
    os.makedirs(os.path.dirname(path(config['weights_out'])), exist_ok=True)

    random.seed(config['seed'])
    torch.manual_seed(config['seed'])

    records = load_records(config)
    train, val, test = stratified_split(records, config['split'], config['seed'])
    print(f"split : {len(train)} train / {len(val)} val / {len(test)} test")

    head, best, history = fit(train, val, config)
    torch.save(head.state_dict(), path(config['weights_out']))

    out_dir = path(config['output_dir'])
    pd.DataFrame(history).to_csv(os.path.join(out_dir, 'training_metrics.csv'), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    h = pd.DataFrame(history)
    ax1.plot(h['epoch'], h['train_loss'], label='train')
    ax1.plot(h['epoch'], h['val_loss'], label='validation')
    ax1.set_xlabel('epoch'), ax1.set_ylabel('loss'), ax1.legend(), ax1.grid(alpha=0.3)
    for col, label in (('BP_acc_global', 'accuracy BP'), ('TP_acc_global', 'accuracy TP'), ('TP_f1_global', 'F1 macro TP')):
        ax2.plot(h['epoch'], h[col], label=label)
    ax2.axvline(best['epoch'], color='grey', ls='--', lw=1, label=f"epoch retenue ({best['epoch']})")
    ax2.set_xlabel('epoch'), ax2.set_ylim(0, 1), ax2.legend(), ax2.grid(alpha=0.3)
    ax2.set_title('validation')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=120)
    plt.close(fig)

    # Évaluation finale sur test avec les poids de l'epoch retenue
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(config['class_weights']))
    test_metrics = evaluate(head, test, criterion)
    for method in ('BP', 'TP'):
        plot_confusions(test_metrics, method, os.path.join(out_dir, f'confusion_{method}_test.png'),
                        f" — jeu de test ({len(test)} images)")
    summary = {'config': config, 'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
               'best_epoch': best['epoch'], 'val': best, 'test': test_metrics}
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nEpoch retenue : {best['epoch']} (F1 macro TP val = {best['TP_f1_global']:.3f})")
    print(f"Test ({len(test)} images, paire annotée détectée par Mask R-CNN : {test_metrics['paire_detectee']:.1%})")
    for method in ('BP', 'TP'):
        print(f"  {method} : " + "  ".join(
            f"{s} acc {test_metrics[f'{method}_acc_{s}']:.1%} / F1 {test_metrics[f'{method}_f1_{s}']:.2f}"
            for s in ('global', 'velo', 'skate')))
    print(f"Poids de la tête HOI : {config['weights_out']}")


if __name__ == "__main__":
    main()
