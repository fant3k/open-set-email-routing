"""Offline email subject routing. The loaded router may serve multiple subjects."""
import argparse
import hashlib
import json
import joblib
import numpy as np
from routing import clean_subject, OUT

class SubjectRouter:
    def __init__(self, use_similarity=False):
        model_path=OUT/"router.joblib"
        self.model,self.threshold=joblib.load(model_path)
        self.encoder=None
        if use_similarity:
            from label_budget import SentenceEncoder, model_files
            audit=json.loads((OUT/"open_set.json").read_text())
            h=hashlib.sha256(model_path.read_bytes()).hexdigest()
            if audit.get("model_sha256")!=h:
                raise ValueError("Open-set calibration does not identify this model. Rebuild open_set.py.")
            self.minimum=audit["thresholds"]["similarity"]
            with np.load(OUT/"novelty_index.npz") as index:
                vectors=index["vectors"];labels=index["classes"]
                self.anchors={label:vectors[labels==label] for label in self.model.classes_}
            self.encoder=SentenceEncoder(model_files(allow_download=False))

    def predict(self,subject):
        text=clean_subject(subject)
        if not text:
            return dict(decision="review",reason="empty after cleaning")
        probs=self.model.predict_proba([text])[0];best=int(probs.argmax())
        label=str(self.model.classes_[best]);score=float(probs[best])
        result=dict(suggestion=label,confidence=score,minimum_confidence=float(self.threshold))
        if score<self.threshold:
            return dict(decision="review",reason="confidence below cutoff",**result)
        if self.encoder is not None:
            vector=self.encoder.transform([text])[0]
            sim=float((self.anchors[label]@vector).max())
            result.update(similarity=sim,minimum_similarity=self.minimum)
            if sim<self.minimum:
                return dict(decision="review",reason="low similarity to historical destination",**result)
        return dict(decision="route",**result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("subject")
    p.add_argument("--open-set",action="store_true",help="also apply the validation-selected similarity gate")
    args=p.parse_args()
    print(json.dumps(SubjectRouter(args.open_set).predict(args.subject),indent=2))
