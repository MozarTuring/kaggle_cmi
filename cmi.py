# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


import argparse, json, math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import random_split, DataLoader

import json
from typing import Dict, List

import numpy as np
import pandas as pd


def func1(inp):
    train1=pd.read_csv(f'/kaggle/input/cmi-detect-behavior-with-sensor-data/{inp}.csv')
    print(len(train1))
    print(train1['subject'].unique().shape)
    train2=pd.read_csv(f'/kaggle/input/cmi-detect-behavior-with-sensor-data/{inp}_demographics.csv')
    print(len(train2))
    print(train2['subject'].unique().shape)
    return train1, train2


train1,train2=func1('train')
test1,test2=func1('test')


def _to_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [c.strip() for c in x.split(",") if c.strip()]
    if isinstance(x, (list, tuple)):
        return list(x)
    raise TypeError(f"Expected list/tuple/str for list-like config, got {type(x)}")


def try_numeric_ratio(series: pd.Series) -> float:
    """Return fraction of non-null values that can be parsed as numbers."""
    s = series.dropna()
    if s.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(s):
        return 1.0
    coerced = pd.to_numeric(s, errors="coerce")
    return float(coerced.notna().mean())


def is_bool_like(series: pd.Series, max_unique: int = 2) -> bool:
    s = series.dropna().astype(str).str.lower().replace(
        {"true": "1", "false": "0", "yes": "1", "no": "0"}
    )
    uniq = set(s.unique())
    uniq.discard("")
    return len(uniq) <= max_unique


def infer_time_variation(df: pd.DataFrame, seq_col: str, col: str) -> float:
    """
    Fraction of sequences where column 'col' takes >1 unique value (i.e., time-varying).
    If seq_col not in df, return 1.0 (assume varying).
    """
    g = df.groupby(seq_col)[col].nunique(dropna=False)
    return float((g > 1).mean())


def infer_feature_types(cfg,df) -> Dict:
    """Infer numeric/categorical + seq/static roles using a dict-based config."""
    # Normalize list-like configs
    drop_cols = _to_list(cfg.get("drop_cols"))

    # Load data
    n_rows = len(df)

    # Candidate columns
    candidates = [c for c in df.columns if c not in drop_cols]

    report_cols: Dict[str, Dict] = {}
    constants, low_coverage, id_like = [], [], []

    # First pass: per-column stats & base types
    for c in candidates:
        s = df[c]
        non_null_frac = float(s.notna().mean())
        nunique = int(s.nunique(dropna=False))
        unique_ratio = nunique / max(1, n_rows)

        if non_null_frac < cfg["min_non_null_frac"]:
            low_coverage.append(c)
            continue

        if nunique <= 1:
            constants.append(c)
            continue

        if unique_ratio >= cfg["id_like_unique_ratio"]:
            id_like.append(c)
            continue

        numeric_score = try_numeric_ratio(s)
        dtype = str(s.dtype)
        bool_like = is_bool_like(s)

        # Decide base type
        if numeric_score >= cfg["numeric_min_ratio"]:
            base_type = "numeric"
            if cfg["treat_bool_as_categorical"] and bool_like:
                base_type = "categorical"
        else:
            base_type = "categorical"

        var_frac=0
        if cfg['seq_col'] in df.columns:
            var_frac = infer_time_variation(df, cfg["seq_col"], c)
        report_cols[c] = {
            "dtype": dtype,
            "non_null_frac": round(non_null_frac, 4),
            "nunique": nunique,
            "unique_ratio": round(unique_ratio, 4),
            "numeric_score": round(numeric_score, 4),
            "bool_like": bool_like,
            "var_frac_across_sequences": round(var_frac, 4),
            "base_type": base_type,
            "role": None,  # filled below
        }

    # Second pass: assign roles
    numeric_seq_cols, numeric_static_cols = [], []
    cat_seq_cols, cat_static_cols = [], []

    for c, info in report_cols.items():
        if info["base_type"] == "numeric":
            if info["var_frac_across_sequences"] > cfg["time_varying_threshold"]:
                numeric_seq_cols.append(c); info["role"] = "numeric_seq"
            else:
                numeric_static_cols.append(c); info["role"] = "numeric_static"
        else:
            if info["var_frac_across_sequences"] > cfg["time_varying_threshold"]:
                cat_seq_cols.append(c); info["role"] = "cat_seq"
            else:
                cat_static_cols.append(c); info["role"] = "cat_static"

    out = {
        "summary": {
            "rows": n_rows,
            "total_columns": len(df.columns),
            "candidates_considered": len(report_cols),
        },
        "config": cfg,
        "numeric_seq_cols": numeric_seq_cols,
        # numeric cols that change within a sequence
        "cat_seq_cols": cat_seq_cols,
        # cat cols that change within a sequence
        "cat_static_cols": cat_static_cols,
        # cat cols that don't change within a sequence
        "numeric_static_cols": numeric_static_cols,
        # numeric cols that don't change within a sequence
        "dropped_columns": {
            "low_coverage_cols": low_coverage,
            "constant_cols": constants,
            "identifier_like_cols": id_like,
        },
        "column_diagnostics": report_cols,
    }

    # Persist JSON if requested
    out_json = cfg.get("out_json")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)

    if cfg.get("verbose", True):
        def short(lst: List[str], k=8):
            return lst if len(lst) <= k else lst[:k] + [f"... (+{len(lst)-k} more)"]
        print("\n=== Inferred Features ===")
        print(" numeric_seq_cols :", short(numeric_seq_cols))
        print(" cat_seq_cols     :", short(cat_seq_cols))
        print(" cat_static_cols  :", short(cat_static_cols))
        print(" numeric_static   :", short(numeric_static_cols))
        print("\n=== Dropped ===")
        print(" low_coverage     :", short(low_coverage))
        print(" constant_cols    :", short(constants))
        print(" identifier_like  :", short(id_like))
        if out_json:
            print(f"\n[OK] Wrote feature inference -> {out_json}")

    return out



data_cfg = {
    "seq_col": "sequence_id",
    "label_col": "gesture",
    # Heuristics
    "numeric_min_ratio": 0.95,         # fraction of parsable numbers to treat as numeric
    "id_like_unique_ratio": 0.90,      # near-unique/row -> identifier-like (exclude from features)
    "time_varying_threshold": 0.0,    # fraction of sequences varying -> time-varying vs static
    "min_non_null_frac": 0.20,         # drop columns with less coverage
    "treat_bool_as_categorical": True,
    # Output
    "out_json": "feature_inference.json",
    "verbose": False,
}


dfs={'seq_train':train1,'seq_test':test1,'static_train':train2,'static_test':test2}

# feature_diagnostics=dict()
# for ele in ['seq','static']:
#     train1c=set(dfs[ele+'_train'].columns)
#     test1c=set(dfs[ele+'_test'].columns)
#     assert len(test1c-train1c)==0
#     data_cfg['drop_cols']=list(train1c-test1c)
#     for subele in ['seq_col','label_col']:
#         if data_cfg[subele] in train1c:
#             data_cfg['drop_cols'].append(data_cfg[subele])
#     feature_diagnostics[ele]=infer_feature_types(data_cfg,dfs[ele+'_train'])

# with open('feature_inference.json','w') as wf:
#     json.dump(feature_diagnostics, wf, indent=2)

with open('/kaggle/input/testdataset/feature_inference.json','r') as f:
    feature_diagnostics=json.load(f)

print(feature_diagnostics['seq']['dropped_columns'])
print(feature_diagnostics['static']['dropped_columns'])


statistics={'seq':{},'static':{}}

# numeric_seq_cols of seq data
numeric_seq_cols=feature_diagnostics['seq']['numeric_seq_cols'].copy()
numeric_seq_cols.remove('sequence_counter')

# train
tmp = dfs['seq_train'].sort_values(["sequence_id", "sequence_counter"])
tmp=tmp.groupby("sequence_id")[numeric_seq_cols].apply(lambda g: g.interpolate(method="linear"))
# only drop index at level 0, which is outer index 'sequence_id' produced by groupby
# the assignment is according to the index rather than row order
tmp=tmp.reset_index(level=0, drop=True)
numeric_seq_m,numeric_seq_std=tmp.mean(),tmp.std()
dfs['seq_train'][numeric_seq_cols]=(tmp-numeric_seq_m)/numeric_seq_std
dfs['seq_train'][numeric_seq_cols]=dfs['seq_train'][numeric_seq_cols].fillna(0)
statistics['seq']['numeric_seq_m']=numeric_seq_m
statistics['seq']['numeric_seq_std']=numeric_seq_std

# numeric_static_cols of static data
numeric_static_cols=feature_diagnostics['static']['numeric_static_cols']
# train
tmp=dfs['static_train'][numeric_static_cols]
statistics['static']['numeric_static_m']=tmp.mean()
statistics['static']['numeric_static_std']=tmp.std()
tmp=tmp.fillna(statistics['static']['numeric_static_m'])
dfs['static_train'][numeric_static_cols]=(tmp-statistics['static']['numeric_static_m'])/statistics['static']['numeric_static_std']

# cat_static_cols of static data
cat_static_cols=feature_diagnostics['static']['cat_static_cols']
# train 
tmp=dfs['static_train']
statistics['static']['cat_static_major']=dict()
for ele in cat_static_cols:
    statistics['static']['cat_static_major'][ele]=tmp[ele].mode()[0]
    tmp[ele] = tmp[ele].fillna(statistics['static']['cat_static_major'][ele])

statistics['static']['cat_static_map_dicts']=dict()
for ele in cat_static_cols:
    freq_rel = tmp[ele].value_counts(normalize=True)
    statistics['static']['cat_static_map_dicts'][ele]=dict()
    for k, v in freq_rel.items():
        if v > 0.001:
            statistics['static']['cat_static_map_dicts'][ele][k]=len(statistics['static']['cat_static_map_dicts'][ele])
    
    tmp[ele]=tmp[ele].map(statistics['static']['cat_static_map_dicts'][ele]).fillna(len(statistics['static']['cat_static_map_dicts'][ele]))


# test
def process_test(inp, datatype, mode):
    if datatype=='seq':
        if mode=='numeric_seq':
            tmp = inp.sort_values(["sequence_id", "sequence_counter"])
            tmp=tmp.groupby("sequence_id")[numeric_seq_cols].apply(lambda g: g.interpolate(method="linear"))
            # only drop index at level 0, which is outer index 'sequence_id' produced by groupby
            # the assignment is according to the index rather than row order
            tmp=tmp.reset_index(level=0, drop=True)
            inp[numeric_seq_cols]=(tmp-statistics['seq']['numeric_seq_m'])/statistics['seq']['numeric_seq_std']
    if datatype=='static':
        if mode=='numeric_static':
            tmp=inp[numeric_static_cols]
            tmp=tmp.fillna(statistics['static']['numeric_static_m'])
            inp[numeric_static_cols]=(tmp-statistics['static']['numeric_static_m'])/statistics['static']['numeric_static_std']
        if mode=='cat_static':
            for ele in cat_static_cols:
                inp[ele] = inp[ele].fillna(statistics['static']['cat_static_major'][ele])
                inp[ele]=inp[ele].map(statistics['static']['cat_static_map_dicts'][ele]).fillna(len(statistics['static']['cat_static_map_dicts'][ele]))

process_test(dfs['seq_test'], 'seq', 'numeric_seq')
process_test(dfs['static_test'],'static', 'numeric_static')
process_test(dfs['static_test'],'static', 'cat_static')


train=pd.merge(dfs['seq_train'], dfs['static_train'], left_on='subject', right_on='subject', how='left')


tmp=train.groupby('sequence_id')['sequence_id'].count().value_counts()
tmp_percent=tmp.cumsum()/tmp.sum()
tmp_percent[tmp_percent<=0.95]


train[data_cfg['label_col']], uniques = pd.factorize(train[data_cfg['label_col']])


PAD_VALUE=0


class HeliosMixedDataset(Dataset):
    def __init__(self, df: pd.DataFrame,
                 seq_col: str, label_col: str):
        self.seq_col, self.label_col = seq_col, label_col
        self.numeric_static_cols = feature_diagnostics['static']['numeric_static_cols']
        self.numeric_seq_cols = feature_diagnostics['seq']['numeric_seq_cols']
        self.cat_seq_cols = []
        self.cat_static_cols = feature_diagnostics['static']['cat_static_cols']

        self._by_seq = {sid: g for sid, g in df.groupby(seq_col)}
        self.seq_ids = list(df[seq_col].unique())
        print(len(self.seq_ids),self.seq_ids[:10])
        self.y = []
        for sid in self.seq_ids:
            lbl = self._by_seq[sid][label_col].iloc[0]
            self.y.append(lbl)

    def __len__(self): return len(self.seq_ids)

    def __getitem__(self, idx):
        sid = self.seq_ids[idx]
        g = self._by_seq[sid]

        Xn_seq = g[self.numeric_seq_cols].to_numpy(dtype=np.float32)
        Xn_static = g[self.numeric_static_cols].to_numpy(dtype=np.float32)[0,:]

        # static categorical (Cstat,)
        Xc_static = g[self.cat_static_cols].to_numpy(dtype=np.int32)[0,:]

        y = self.y[idx]
        ret={
            'x_seq':torch.from_numpy(Xn_seq),
            'x_num':torch.from_numpy(Xn_static),
            'x_cat':torch.from_numpy(Xc_static),
            'y':torch.tensor(y, dtype=torch.long)
        }
        for k, v in ret.items():
            if torch.isnan(v).any():
                exit(f"Found nan in {k}, {sid}")
        return ret

import math
from dataclasses import dataclass
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
def collate_batch(
    batch: List[Dict],
    pad_value: float = 0.0,
    max_len: Optional[int] = None,               # hard cap on time length
    truncation: str = "tail",                    # 'tail' | 'head' | 'center' | 'random' | 'stride'
) -> Dict[str, Optional[torch.Tensor]]:
    """
    Pads variable-length sequences; clips per-sample length to at most `max_len`.

    truncation modes:
      - 'tail':   keep the most recent max_len steps (right-truncate)  [good for TS classification]
      - 'head':   keep the earliest max_len steps (left-truncate)
      - 'center': keep a centered window of size max_len
      - 'random': keep a random contiguous window of size max_len (data augmentation)
      - 'stride': uniform downsample to <= max_len (preserves coverage; near-uniform indices)
    """
    B = len(batch)
    lens = [b["x_seq"].shape[0] for b in batch]
    d1   = batch[0]["x_seq"].shape[1]

    # batch target length = min(batch_max, max_len) if provided
    batch_Tmax = max(lens)
    T_pad = min(batch_Tmax, max_len) if max_len is not None else batch_Tmax

    x_seq = torch.full((B, T_pad, d1), pad_value, dtype=torch.float32)
    attention_mask = torch.zeros((B, T_pad), dtype=torch.bool)

    for i, b in enumerate(batch):
        X = b["x_seq"]            # [Ti, d1]
        Ti = X.shape[0]

        if Ti <= T_pad:
            # no truncation needed
            x_seq[i, :Ti] = X
            attention_mask[i, :Ti] = True
        else:
            if truncation == "tail":
                start = Ti - T_pad
                seg = X[start:Ti]
            elif truncation == "head":
                seg = X[:T_pad]
            elif truncation == "center":
                start = (Ti - T_pad) // 2
                seg = X[start:start + T_pad]
            elif truncation == "random":
                start = torch.randint(0, Ti - T_pad + 1, (1,)).item()
                seg = X[start:start + T_pad]
            elif truncation == "stride":
                # near-uniform subsample to <= T_pad, then take the last T_pad if still longer
                stride = math.ceil(Ti / T_pad)
                idx = torch.arange(0, Ti, stride)
                if idx.numel() > T_pad:
                    idx = idx[-T_pad:]     # bias to recent steps
                seg = X[idx]
                if seg.shape[0] < T_pad:   # pad if fewer due to rounding
                    pad_needed = T_pad - seg.shape[0]
                    x_seq[i, :seg.shape[0]] = seg
                    attention_mask[i, :seg.shape[0]] = True
                    continue
            else:
                raise ValueError(f"Unknown truncation mode: {truncation}")

            x_seq[i] = seg
            attention_mask[i] = True

    # Optional static features
    has_num = ("x_num" in batch[0]) and (batch[0]["x_num"] is not None)
    x_num = torch.stack([b["x_num"] for b in batch], dim=0) if has_num else None

    has_cat = ("x_cat" in batch[0]) and (batch[0]["x_cat"] is not None)
    x_cat = torch.stack([b["x_cat"] for b in batch], dim=0) if has_cat else None

    y = torch.tensor([int(b["y"]) for b in batch], dtype=torch.long)

    ret={
        "x_seq": x_seq,                      # [B, T_pad, d1]
        "attention_mask": attention_mask,    # [B, T_pad]
        "x_num": x_num,                      # [B, d2] or None
        "x_cat": x_cat.to(torch.long),                      # [B, d3] or None
        "y": y,                              # [B]
    }

    for k, v in ret.items():
        if torch.isnan(v).any():
            exit(f"Found nan in {k}")

    return ret



dataset=HeliosMixedDataset(train,data_cfg['seq_col'],data_cfg['label_col'])


MAX_LEN=300
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

# Split
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Loaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,collate_fn=lambda b: collate_batch(b, pad_value=PAD_VALUE, max_len=MAX_LEN, truncation="tail"))
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,collate_fn=lambda b: collate_batch(b, pad_value=PAD_VALUE, max_len=MAX_LEN, truncation="tail"))

for ele in train_loader:
    print(ele)
    break


def choose_embed_dim(vocab_size: int) -> int:
    if vocab_size <= 2: return 4
    return int(max(4, min(64, round(1.6 * (vocab_size ** 0.56)))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)].to(x.dtype))


# --- Config ---
@dataclass
class ModelCfg:
    # Input dims
    d1: 333                         # time-varying numeric dim per step
    d2: int = 4                    # static numeric dim
    d3: int = 3                     # number of static categorical fields
    pad_value: float = 0.0

    # Transformer
    max_len: int = 2048
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 4
    dim_ff: int = 1024
    dropout: float = 0.1

    # Classifier
    num_classes: int = 2
    # fusion head width
    head_hidden: int = 256
    # optional gating on CLS using static vector
    use_static_gate: bool = True


class CLSFusionTransformer(nn.Module):
    """
    Inputs:
      x_seq: [B, T, d1]  (float, padded)
      x_num: [B, d2]     (float, optional)
      x_cat: [B, d3]     (long,  optional)
      attention_mask: [B, T] (bool, True=valid) optional
    Output:
      logits: [B, num_classes]
    """
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg

        # seq projection
        self.seq_in = nn.Linear(cfg.d1, cfg.d_model)

        # CLS token (we force CLS pooling here)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # positional encoding
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len + 1, cfg.dropout)

        # transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_ff,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)

        # static encoders
        self.num_norm = nn.BatchNorm1d(cfg.d2) if cfg.d2 > 0 else None
        self.num_enc = nn.Sequential(
            nn.Linear(cfg.d2, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        ) if cfg.d2 > 0 else None

        if cfg.d3 > 0:
            tmp=list()
            total_cat_emb_dim=0
            for ele in feature_diagnostics['static']['cat_static_cols']:
                tmp_vocab_size=len(statistics['static']['cat_static_map_dicts'][ele])
                tmp_dim=choose_embed_dim(tmp_vocab_size)
                total_cat_emb_dim += tmp_dim
                tmp.append(nn.Embedding(tmp_vocab_size, tmp_dim))
            self.cat_embs = nn.ModuleList(tmp)
            self.cat_proj = nn.Sequential(
                nn.Linear(total_cat_emb_dim, cfg.d_model // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
        else:
            self.cat_embs = None
            self.cat_proj = None

        # static fuse -> s
        static_in = 0
        static_in += (cfg.d_model // 2) if self.num_enc is not None else 0
        static_in += (cfg.d_model // 2) if self.cat_proj is not None else 0
        self.static_fuse = nn.Sequential(
            nn.LayerNorm(static_in),
            nn.Linear(static_in, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        ) if static_in > 0 else None

        # optional static gate on CLS (elementwise)
        if cfg.use_static_gate and self.static_fuse is not None:
            self.cls_gate = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.Sigmoid()
            )
        else:
            self.cls_gate = None

        # classification head on concat([CLS, s])
        fusion_dim = cfg.d_model + (cfg.d_model if self.static_fuse is not None else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, cfg.num_classes),
        )

        # init
        nn.init.trunc_normal_(self.seq_in.weight, std=0.02); nn.init.zeros_(self.seq_in.bias)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)

    # ---- helpers ----
    def _infer_mask(self, x_seq: torch.Tensor) -> torch.Tensor:
        pad_val = torch.as_tensor(self.cfg.pad_value, dtype=x_seq.dtype, device=x_seq.device)
        # valid if any feature != pad_val
        return ~torch.all(torch.isclose(x_seq, pad_val), dim=-1)  # [B,T] True=valid

    def _encode_static(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        parts = []
        if self.num_enc is not None and x_num is not None:
            if self.num_norm is not None:
                parts.append(self.num_enc(self.num_norm(x_num)))
            else:
                parts.append(self.num_enc(x_num))
        if self.cat_embs is not None and x_cat is not None:
            embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)]  # each [B,E]
            cat = torch.cat(embs, dim=-1)  # [B, d3*E]
            parts.append(self.cat_proj(cat))
        if not parts:
            return None
        h = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]  # [B, static_in]
        return self.static_fuse(h) if self.static_fuse is not None else h  # [B, D]

    # ---- forward ----
    def forward(
        self,
        x_seq: torch.Tensor,                      # [B,T,d1]
        x_num: Optional[torch.Tensor] = None,     # [B,d2]
        x_cat: Optional[torch.Tensor] = None,     # [B,d3] (long)
        attention_mask: Optional[torch.Tensor] = None,  # [B,T] True=valid
    ) -> torch.Tensor:
        B, T, _ = x_seq.shape
        # print(f'x_seq: {x_seq}, x_num: {None if x_num is None else x_num}, x_cat: {None if x_cat is None else x_cat}, attention_mask: {None if attention_mask is None else attention_mask}')
        x = self.seq_in(x_seq)  # [B,T,D]
        # print('after seq_in',x.shape,x)

        # mask
        if attention_mask is None:
            attention_mask = self._infer_mask(x_seq)   # True=valid
        else:
            attention_mask = attention_mask.bool()

        # prepend CLS
        cls = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)                 # [B,T+1,D]
        attention_mask = torch.cat(
            [torch.ones(B, 1, dtype=torch.bool, device=x.device), attention_mask], dim=1
        )                                              # [B,T+1]

        # positions + encode
        x = self.pos(x)
        key_padding_mask = ~attention_mask             # True=PAD
        enc = self.encoder(x, src_key_padding_mask=key_padding_mask)  # [B,T+1,D]

        # print('enc',enc.shape,enc)
        # CLS
        cls_out = enc[:, 0, :]                         # [B,D]

        # static vector
        s = self._encode_static(x_num, x_cat)          # [B,D] or None

        # optional gating of CLS using static info
        if self.cls_gate is not None and s is not None:
            gate = self.cls_gate(s)                    # [B,D] in (0,1)
            cls_out = cls_out * gate

        # fuse [CLS ; s] (or just CLS if no static)
        if s is not None:
            fused = torch.cat([cls_out, s], dim=-1)    # [B, 2D]
        else:
            fused = cls_out                            # [B, D]

        logits = self.head(fused)                      # [B,C]
        return logits



import math
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader




# --------------------------------
# Train / Eval helpers
# --------------------------------
@dataclass
class TrainCfg:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    amp: bool = True              # mixed precision if CUDA
    num_workers: int = 2
    pin_memory: bool = True
    save_path: str = "best.pt"    # best checkpoint by val_acc


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item()


def move_to_device(x, device):
    if x is None:
        return None
    return x.to(device, non_blocking=True)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> Dict[str, float]:
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0.0, 0
    for batch in loader:
        x_seq = move_to_device(batch["x_seq"], device)
        attn  = move_to_device(batch["attention_mask"], device)
        x_num = move_to_device(batch["x_num"], device)
        x_cat = move_to_device(batch["x_cat"], device)
        y     = move_to_device(batch["y"], device)

        logits = model(x_seq, x_num=x_num, x_cat=x_cat, attention_mask=attn)
        loss = loss_fn(logits, y)

        total_loss += loss.item() * y.size(0)
        total_correct += (logits.argmax(-1) == y).sum().item()
        total_count += y.size(0)

    return {
        "loss": total_loss / max(1, total_count),
        "acc": total_correct / max(1, total_count),
    }


def train_one_epoch(
    epoch: int,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss_fn: nn.Module,
    grad_clip_norm: float = 1.0,
    amp: bool = True,
) -> Dict[str, float]:
    model.train()
    total_loss, total_correct, total_count = 0.0, 0.0, 0

    use_amp = amp and torch.cuda.is_available()

    step=0
    for batch in loader:
        x_seq = move_to_device(batch["x_seq"], device)
        attn  = move_to_device(batch["attention_mask"], device)
        x_num = move_to_device(batch["x_num"], device)
        x_cat = move_to_device(batch["x_cat"], device)
        y     = move_to_device(batch["y"], device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x_seq, x_num=x_num, x_cat=x_cat, attention_mask=attn)
            loss = loss_fn(logits, y)

        if isinstance(scaler, torch.amp.GradScaler):
            scaler.scale(loss).backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:  # CPU / no-AMP
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_correct += (logits.argmax(-1) == y).sum().item()
        total_count += y.size(0)
        # if step % 100 == 0:
        #     print(f'epoch: {epoch}, step: {step}, loss: {loss.item()}')
        step+=1
        if torch.isnan(loss):
            exit(f"Loss is NaN, batch: {batch}")

    return {
        "loss": total_loss / max(1, total_count),
        "acc": total_correct / max(1, total_count),
    }

import time
def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: TrainCfg,
    class_weights: Optional[torch.Tensor] = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    use_amp = cfg.amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda',enabled=use_amp)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    best_val_acc = -1.0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        tmp_start=time.time()
        train_metrics = train_one_epoch(epoch,
            model, train_loader, device, optimizer, scaler, loss_fn,
            grad_clip_norm=cfg.grad_clip_norm, amp=use_amp
        )

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device, loss_fn)
            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]
                torch.save({"model": model.state_dict(), "epoch": epoch}, cfg.save_path)
        else:
            val_metrics = {"loss": float("nan"), "acc": float("nan")}

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} | "
            f"val_loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f}"
            f" | time {time.time()-tmp_start:.1f}s"
        )

    # optional: load best
    if val_loader is not None and best_val_acc >= 0:
        ckpt = torch.load(cfg.save_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded best checkpoint from epoch {ckpt['epoch']} (val_acc={best_val_acc:.4f})")

    return history


cfg = ModelCfg(
    d1=333, d2=4, d3=3,
    num_classes=18,
    d_model=128, nhead=2, num_layers=3, dim_ff=128,
    dropout=0.1, pad_value=PAD_VALUE,
    head_hidden=128, use_static_gate=True,
)
model = CLSFusionTransformer(cfg)

# 4) (Optional) class weights for imbalance
# from collections import Counter
# counts = Counter([it["y"] for it in items_train])
# weights = torch.tensor([1.0 / counts[c] for c in range(NUM_CLASSES)], dtype=torch.float32)

# 5) Train
tcfg = TrainCfg(epochs=10, batch_size=32, lr=2e-4, save_path="best.pt", weight_decay=5e-2)
history = fit(model, train_loader, val_loader, tcfg)  # pass class_weights=weights if you computed them

# 6) Final evaluation on val (best checkpoint already loaded by fit)
# metrics = evaluate(model, val_loader, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
#                    loss_fn=nn.CrossEntropyLoss())
# print(metrics)


import polars as pl
def predict(sequence: pl.DataFrame, demographics: pl.DataFrame) -> str:
    print('hhh')
    df_seq = sequence.to_pandas()
    df_static=demographics.to_pandas()

    process_test(df_seq, 'seq', 'numeric_seq')
    
    process_test(df_static,'static', 'numeric_static')
    process_test(df_static,'static', 'cat_static')


    test=pd.merge(df_seq, df_static, left_on='subject', right_on='subject', how='left')

    test[data_cfg['label_col']]=0

    test_dataset=HeliosMixedDataset(test,data_cfg['seq_col'],data_cfg['label_col'])

    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False,collate_fn=lambda b: collate_batch(b, pad_value=PAD_VALUE, max_len=MAX_LEN, truncation="tail"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for batch in test_loader:
        print(batch)
        x_seq = move_to_device(batch["x_seq"], device)
        attn  = move_to_device(batch["attention_mask"], device)
        x_num = move_to_device(batch["x_num"], device)
        x_cat = move_to_device(batch["x_cat"], device)
        y     = move_to_device(batch["y"], device)
        model.eval()
        logits=model(x_seq, x_num=x_num, x_cat=x_cat, attention_mask=attn)
        idx=int(logits.argmax(1)[0])


    return str(uniques[idx])


import kaggle_evaluation.cmi_inference_server
inference_server = kaggle_evaluation.cmi_inference_server.CMIInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(
        data_paths=(
            '/kaggle/input/cmi-detect-behavior-with-sensor-data/test.csv',
            '/kaggle/input/cmi-detect-behavior-with-sensor-data/test_demographics.csv',
        )
    )
