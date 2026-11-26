"""Paired few-label experiment with a frozen public sentence encoder."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from routing import DATA, LABELS, OUT, fit_model, load_topics, save, split

REV="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES={"model.onnx":("onnx/model.onnx","6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
       "tokenizer.json":("tokenizer.json","cb202bfe2e3c98645018a6d12f182a434c9d3e02")}
SEEDS=[7,19,41,83,137]

def checksum(path, expected):
    git=len(expected)==40
    h=hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while block:=f.read(1<<20):
            h.update(block)
    return h.hexdigest()

def model_files(allow_download):
    folder=DATA/"encoder";folder.mkdir(exist_ok=True)
    for name,(remote,digest) in FILES.items():
        p=folder/name
        if p.exists() and checksum(p,digest)==digest:
            continue
        if not allow_download:
            raise FileNotFoundError("Pinned local encoder unavailable. Reproduce label_budget.py first.")
        tmp=p.with_suffix(".partial")
        url=f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REV}/{remote}"
        subprocess.run(["curl","-fsSL","--retry","3","--max-time","300",url,"-o",str(tmp)],check=True)
        if checksum(tmp,digest)!=digest: raise ValueError("Model checksum mismatch")
        tmp.replace(p)
    return folder

class SentenceEncoder:
    def __init__(self, folder):
        self.tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.tok.enable_truncation(max_length=128);self.tok.enable_padding(pad_id=0,pad_token="[PAD]")
        options=ort.SessionOptions();options.intra_op_num_threads=6;options.inter_op_num_threads=1
        self.engine=ort.InferenceSession(str(folder/"model.onnx"),options,providers=["CPUExecutionProvider"])

    def transform(self,texts):
        a=np.empty((len(texts),384),dtype=np.float32)
        # Length grouping reduces padding. The output is restored to the original row order.
        order=np.argsort([len(text) for text in texts],kind="stable")
        for i in range(0,len(texts),64):
            idx=order[i:i+64];batch=self.tok.encode_batch([texts[j] for j in idx])
            mask=np.asarray([v.attention_mask for v in batch],dtype=np.int64)
            tensors=dict(input_ids=np.array([v.ids for v in batch],dtype=np.int64),attention_mask=mask,
                         token_type_ids=np.asarray([v.type_ids for v in batch],dtype=np.int64))
            hidden=self.engine.run(None,{d.name:tensors[d.name] for d in self.engine.get_inputs()})[0]
            if hidden.ndim!=3 or hidden.shape[:2]!=mask.shape: raise ValueError("Unexpected encoder output")
            pooled=(hidden*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
            a[idx]=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
        if not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4):
            raise ValueError("Invalid embeddings")
        return a

def encode(rows):
    folder=model_files(allow_download=True)
    inputs_digest=hashlib.sha256((REV+"|"+"".join(r["id"] for r in rows)).encode()).hexdigest()
    dest=folder/(inputs_digest+".npy")
    if dest.exists():
        a=np.load(dest)
        if a.shape==(len(rows),384) and np.isfinite(a).all(): return a
    a=SentenceEncoder(folder).transform([r["text"] for r in rows])
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as f:np.save(f,a)
    tmp.replace(dest)
    return a

def main():
    rows,_=load_topics();train,_,test=split(rows,2025)
    embeddings=encode(train+test)
    tr,te=embeddings[:len(train)],embeddings[len(train):]
    y=np.asarray([r["label"] for r in train]);target=[r["label"] for r in test]
    text=[r["text"] for r in test]
    groups=[np.flatnonzero(y==label) for label in LABELS]
    table=[]
    def evaluate(idx,budget,seed):
        lr=LogisticRegression(C=2,max_iter=350).fit(tr[idx],y[idx])
        centers=np.stack([tr[idx[y[idx]==label]].mean(0) for label in LABELS])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        lexical=fit_model("combined",[train[i] for i in idx])
        preds={"word_char":lexical.predict(text),"encoder_linear":lr.predict(te),
               "encoder_centroid":np.asarray(LABELS)[(te@centers.T).argmax(1)]}
        for k,pred in preds.items():
            table.append(dict(per_class=budget,seed=seed,method=k,n_labels=len(idx),
                              macro_f1=float(f1_score(target,pred,labels=LABELS,average="macro",zero_division=0))))
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        shuffled=[rng.permutation(g) for g in groups]
        for n in (4,16,64,256):
            if min(map(len,groups))>=n: evaluate(np.concatenate([g[:n] for g in shuffled]),n,seed)
    evaluate(np.arange(len(train)),"all",0)
    save(OUT/"label_budget.json",dict(test_year=2025,n_test=len(test),model_revision=REV,results=table))
    print(len(table),"measured method/budget/seed combinations")
if __name__=="__main__":
    main()
