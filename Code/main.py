from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pandas as pd
import numpy as np
import random
import argparse
from pathlib import Path
import os
import scipy.sparse as sp


from utils import scRNADataset, load_data, Evaluation
from PytorchTools import EarlyStopping
from model import LLM_GAT_GRN

parser = argparse.ArgumentParser(description="LLM-GAT-GRN (BVGG+SDHC+UHAL)")


parser.add_argument('--epochs', type=int, default=300)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--seed', type=int, default=8)


parser.add_argument('--flag', type=bool, default=False)
parser.add_argument('--loop', type=bool, default=False)
parser.add_argument('--alpha', type=float, default=0.2)
parser.add_argument('--dropout', type=float, default=0.1)


parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--net', type=str, default='Specific')
parser.add_argument('--data', type=str, default='hHEP')

parser.add_argument('--num', type=int, default=500)
parser.add_argument('--hidden_dim', type=int, nargs='+', default=[128 , 64, 32])
parser.add_argument('--num_head', type=int, nargs='+', default=[3, 3, 6])
parser.add_argument('--output_dim', type=int, default=32)
parser.add_argument('--Type', type=str, default='MLP', choices=['dot', 'cosine', 'MLP'])
parser.add_argument('--llm_layer_idx', type=int, default=-2)
parser.add_argument('--sparsify_mode', type=str, default='topk', choices=['topk'],
                    help='')
parser.add_argument('--top_k', type=int, default=55, help='')
parser.add_argument('--lambda_kl', type=float, default=1, help='')
parser.add_argument('--lambda_uhal', type=float, default=0.1, help='')

args = parser.parse_args()


seed = args.seed
random.seed(seed)
torch.manual_seed(seed)
np.random.seed(seed)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
datasetpath = Path("Dataset/Benchmark Dataset")
base_path = PROJECT_ROOT / datasetpath / f"{args.net} Dataset" / args.data / f"TFs+{args.num}"

exp_file = base_path / "BL--ExpressionData.csv"
tf_file = base_path / "TF.csv"
split_dir = PROJECT_ROOT / args.net / f"{args.data} {args.num}"
train_file = split_dir / "Train_set.csv"
val_file = split_dir / "Validation_set.csv"
test_file = split_dir / "Test_set.csv"
result_dir = PROJECT_ROOT / "Result" / args.net / f"{args.data} {args.num}"
result_dir.mkdir(parents=True, exist_ok=True)


Z_path = result_dir / f"Z_LLM_layer{args.llm_layer_idx}.pt"
Z_path_fallback = result_dir / "Z_LLM.pt"
best_ckpt = result_dir / f"Best_Q1_Model_{args.data}_{args.num}.pt"



data_input = pd.read_csv(exp_file, index_col=0)
loader = load_data(data_input)
feature = loader.exp_data()
x_expr = torch.from_numpy(feature).to(device)  # [N, Cells]


train_data_np = pd.read_csv(train_file, index_col=0).values
val_data_np = pd.read_csv(val_file, index_col=0).values
test_data_np = pd.read_csv(test_file, index_col=0).values

val_data_tensor = torch.from_numpy(val_data_np).to(device)
test_data_tensor = torch.from_numpy(test_data_np).to(device)

tf = pd.read_csv(tf_file, index_col=0)['index'].values.astype(np.int64)
tf = torch.from_numpy(tf).to(device)


train_load = scRNADataset(train_data_np, x_expr.shape[0], flag=args.flag)
adj_sp = train_load.Adj_Generate(tf, loop=args.loop)


adj_orig_dense = torch.from_numpy(adj_sp.toarray()).float().to(device)


if Z_path.exists():
    real_path = Z_path
elif Z_path_fallback.exists():
    real_path = Z_path_fallback
else:
    raise FileNotFoundError("LLM embedding not found.")

Z_pack = torch.load(real_path, map_location="cpu")
Z_LLM = Z_pack["Z_LLM"].to(device).float()
llm_dim = Z_LLM.shape[1]


align_mask = (Z_LLM.abs().sum(dim=1) > 1e-6).float().view(-1, 1)



model = LLM_GAT_GRN(
    expr_dim=x_expr.size(1),
    llm_dim=llm_dim,
    hidden_dims=args.hidden_dim,
    num_heads=args.num_head,
    output_dim=args.output_dim,
    alpha=args.alpha,
    decoder_type=args.Type,
    dropout=args.dropout,
    num_nodes=x_expr.size(0),
    device=device,
    top_k=args.top_k,
    sparsify_mode=args.sparsify_mode,
    edge_threshold=args.edge_threshold
).to(device)

optimizer = Adam(model.parameters(), lr=args.lr)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
early_stopping = EarlyStopping(save_path=best_ckpt, patience=20, verbose=True, mode='max')
bce_logits = torch.nn.BCEWithLogitsLoss()


if args.sparsify_mode == 'topk':
    print(f">>> BVGG sparsify_mode = topk ")



def compute_uhal_loss(h_aligned, z_llm, log_var, mask):


    mse = (h_aligned - z_llm).pow(2).mean(dim=1, keepdim=True)


    log_var = torch.clamp(log_var, min=-10, max=10)
    precision = torch.exp(-log_var)


    loss_node = 0.5 * precision * mse + 0.5 * log_var


    loss_masked = loss_node * mask


    return loss_masked.sum() / (mask.sum() + 1e-6)





for epoch in range(args.epochs):
    print(f"\n>>> Epoch {epoch + 1:03d}/{args.epochs}")
    model.train()
    total_loss = 0.0

    train_loader = DataLoader(train_load, batch_size=args.batch_size, shuffle=True)

    for train_x, train_y in train_loader:
        train_x = train_x.to(device)
        train_y = train_y.to(device).float().view(-1, 1)

        optimizer.zero_grad()


        pred, h_aligned, log_var, kl_loss = model(x_expr, adj_orig_dense, Z_LLM, train_x)


        if args.Type in ["dot", "MLP"]:
            loss_main = bce_logits(pred, train_y)
        else:
            loss_main = F.binary_cross_entropy(torch.sigmoid(pred), train_y)


        loss_uhal = compute_uhal_loss(h_aligned, Z_LLM, log_var, align_mask)


        loss = loss_main + args.lambda_kl * kl_loss + args.lambda_uhal * loss_uhal

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # =================  =================
    model.eval()
    with torch.no_grad():
        pred_val, _, _, _ = model(x_expr, adj_orig_dense, Z_LLM, val_data_tensor[:, :2])

        if args.Type == 'cosine':
            score_eval = torch.sigmoid(pred_val)
        else:
            score_eval = pred_val

        AUC, AUPR, _ = Evaluation(y_pred=score_eval, y_true=val_data_tensor[:, -1], flag=args.flag)

    print(f"Epoch {epoch + 1:03d} | Loss: {avg_loss:.4f} | Val AUC: {AUC:.4f} | Val AUPR: {AUPR:.4f}")

    early_stopping(AUC, model)
    scheduler.step(AUC)

    if early_stopping.early_stop:
        print("> Early stopping triggered.")
        break



model.load_state_dict(torch.load(best_ckpt))
model.eval()

with torch.no_grad():
    pred_test, _, _, _ = model(x_expr, adj_orig_dense, Z_LLM, test_data_tensor[:, :2])

    if args.Type == 'cosine':
        score_test = torch.sigmoid(pred_test)
    else:
        score_test = pred_test

    AUC_test, AUPR_test, _ = Evaluation(y_pred=score_test, y_true=test_data_tensor[:, -1], flag=args.flag)


print(f"Final Test Result")
print(f"AUC:  {AUC_test:.6f}, AUPR: {AUPR_test:.6f}")
