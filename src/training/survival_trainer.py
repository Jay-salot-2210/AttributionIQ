import torch
import torch.nn as nn
import optuna
import mlflow
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from lifelines.utils import concordance_index

from src.models.han_model import create_han_model
from src.models.survival_model import DeepSurv

def calculate_dynamic_pos_weight(train_data):
    labels = train_data['user'].y
    pos_count = (labels ==1).sum().item()
    neg_count = (labels ==0).sum().item()
    weight = neg_count/pos_count if pos_count>0 else 1.0
    return torch.tensor([weight],dtype=torch.float)

def cox_partial_likelihood_loss(hazard_scores, events, times):
    idx = torch.argsort(times,descending=True)
    hazard_scores = hazard_scores[idx]
    events = events[idx]

    risk_set_log_sum = torch.logcumsumexp(hazard_scores, dim=0)
    loss = -(hazard_scores-risk_set_log_sum)*events
    return loss.sum()/(events.sum()+1e-8)

def train_dual_head_model(han_model, survival_model, classifier_head,train_data, optimizer, bce_loss_fn, epochs=100):
    han_model.train()
    survival_model.train()
    classifier_head.train()

    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass HAN
        out_dict = han_model(train_data.x_dict, train_data.edge_index_dict)
        user_embeddings = out_dict['user']

        # forward pass classifier head
        logits = classifier_head(user_embeddings).squeeze(-1)
        loss_clf = bce_loss_fn(logits, train_data['user'].y)

        # forward pass survival head
        hazard_scores = survival_model(user_embeddings).squeeze(-1)
        loss_surv = cox_partial_likelihood_loss(
            hazard_scores,
            train_data['user'].event,
            train_data['user'].time
        )

        # Backprop
        total_loss = loss_clf + loss_surv
        total_loss.backward()
        optimizer.step()

def evaluate_metrics(han_model, survival_model, classifier_head, eval_data):
    han_model.eval()
    survival_model.eval()
    classifier_head.eval()

    with torch.no_grad():
        out_dict = han_model(eval_data.x_dict, eval_data.edge_index_dict)
        user_embeddings = out_dict['user']

        # classifier prediction
        logits = classifier_head(user_embeddings).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        labels = eval_data['user'].y.cpu().numpy()

        # survival prediction
        hazard_score = survival_model(user_embeddings).squeeze(-1).cpu().numpy()
        times = eval_data['user'].time.cpu().numpy()
        events = eval_data['user'].event.cpu().numpy()

    roc_auc = roc_auc_score(labels,probs)
    pr_auc = average_precision_score(labels,probs)

    c_index = concordance_index(times, - hazard_score, events)

    return roc_auc, pr_auc, c_index

def objective(trial, train_data, val_data, graph_metadata):
    hidden_dim = trial.suggest_categorical('hidden_dim',[16,32,64])
    heads = trial.suggest_int('heads',1,4)
    lr = trial.suggest_float('lr',1e-4,1e-2,log=True)
    dropout = trial.suggest_float('dropout',0.1,0.5)

    han_model = create_han_model(graph_metadata, hidden_dim = hidden_dim, out_dim =32, heads = heads)
    survival_model = DeepSurv(input_dim=32, hidden_dim=16)

    classifier_head = nn.Linear(32,1)

    optimizer = torch.optim.Adam(
        list(han_model.parameters())+
        list(survival_model.parameters())+
        list(classifier_head.parameters()),
        lr  = lr,
        weight_decay = 1e-5
    )

    # Dynamic loss weighted
    pos_weight = calculate_dynamic_pos_weight(train_data)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    with mlflow.start_run(nested=True):
        mlflow.log_params(trial.params)

        # training
        train_dual_head_model(han_model,survival_model,classifier_head,train_data,optimizer,bce_loss_fn,epochs=50)

        # evaluate
        val_roc_auc,val_pr_auc,val_c_index=evaluate_metrics(han_model, survival_model, classifier_head, val_data)

        # Log metrics to MLFLOW
        mlflow.log_metrics({
            "val_roc_auc":val_roc_auc,
            "val_pr_auc":val_pr_auc,
            "val_c_index":val_c_index
        })

    return val_pr_auc