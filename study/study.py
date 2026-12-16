"""Synthetic subscription snapshots and next-month outcomes."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def generate(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 61, n)
    tickets = rng.poisson(1.1, n)
    inactive = rng.integers(0, 31, n)
    monthly = rng.binomial(1, .6, n)
    logit = -3.4 - .026*tenure + .48*tickets + .091*inactive + .8*monthly
    return np.column_stack((tenure, tickets, inactive, monthly)), rng.binomial(1, 1/(1+np.exp(-logit)))


def campaign(y, scores, fraction, save_rate=.2, margin=80, cost=3):
    if not 0 < fraction <= 1 or not y.sum():
        raise ValueError('Need a positive budget and at least one churn event')
    k = max(1, int(len(y)*fraction))
    hits = int(y[np.argsort(-scores, kind='stable')[:k]].sum())
    return dict(budget=f'{fraction:.0%}', lift=hits/k/y.mean(), contacted=k, events=hits,
                precision=hits/k, recall=hits/y.sum(), prevalence=y.mean(),
                scenario_net=hits*save_rate*margin-k*cost)


def run():
    x, y = generate()
    train, test, yr, yt = train_test_split(x, y, stratify=y, test_size=.3, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, yr)
    scores = model.predict_proba(test)[:, 1]
    return [campaign(yt, scores, q) for q in (.05, .1, .2, .5, 1.)]
