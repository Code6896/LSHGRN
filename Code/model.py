import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import DenseGATConv
import math



class BVGG_Module(nn.Module):
    def __init__(
        self,
        llm_dim,
        expr_dim,
        num_nodes,
        device,
        top_k=30,
        sparsify_mode='topk',
        edge_threshold=0.7
    ):
        super(BVGG_Module, self).__init__()
        self.device = device
        self.num_nodes = num_nodes


        self.top_k = top_k


        self.sparsify_mode = sparsify_mode


        self.edge_threshold = edge_threshold


        self.prior_proj = nn.Linear(llm_dim, 64)


        self.post_proj = nn.Linear(expr_dim, 64)

        self.tau = 1.0

    def get_adj_logits(self, z, mode='prior'):

        h = torch.tanh(self.prior_proj(z)) if mode == 'prior' else torch.tanh(self.post_proj(z))
        h = F.normalize(h, p=2, dim=1)
        adj = torch.mm(h, h.t())
        return adj

    def reparameterize(self, logits):

        y_soft = F.gumbel_softmax(
            torch.stack([logits, -logits], dim=-1),
            tau=self.tau,
            hard=False,
            dim=-1
        )[:, :, 0]
        return y_soft

    def _print_graph_stats(self, mask_generated, mask_final, adj_orig_dense):

        with torch.no_grad():
            eye_mask = torch.eye(self.num_nodes, device=self.device).bool()


            orig_no_diag = adj_orig_dense.clone()
            orig_no_diag[eye_mask] = 0.0
            orig_count = (orig_no_diag > 0.5).sum().item()


            gen_no_diag = mask_generated.clone()
            gen_no_diag[eye_mask] = 0.0
            generated_kept_count = (gen_no_diag > 0.5).sum().item()


            final_no_diag = mask_final.clone()
            final_no_diag[eye_mask] = 0.0

            new_mask = (final_no_diag > 0.5) & (orig_no_diag <= 0.5)
            new_added_count = new_mask.sum().item()




    def sparsify_graph(self, adj_soft, adj_orig_dense):

        eye = torch.eye(self.num_nodes, device=self.device)
        eye_mask = eye.bool()


        adj_for_sparse = adj_soft.clone()
        adj_for_sparse[eye_mask] = -1e9

        if self.sparsify_mode == 'topk':

            k = min(self.top_k, self.num_nodes - 1)
            topk_values, _ = torch.topk(adj_for_sparse, k=k, dim=1)
            min_values = topk_values[:, -1].unsqueeze(1)
            mask_generated = (adj_for_sparse >= min_values).float()

        elif self.sparsify_mode == 'threshold':
            mask_generated = (adj_for_sparse >= self.edge_threshold).float()

        else:
            raise ValueError(f"Unknown sparsify_mode: {self.sparsify_mode}")


        mask_final = torch.max(mask_generated, adj_orig_dense)


        mask_final = torch.max(mask_final, eye)


        self._print_graph_stats(mask_generated, mask_final, adj_orig_dense)


        adj_sparse = mask_final.detach() - adj_soft.detach() + adj_soft

        return adj_sparse

    def forward(self, z_llm, x_expr, adj_orig_dense):

        prior_logits = self.get_adj_logits(z_llm, mode='prior')


        post_logits = self.get_adj_logits(x_expr, mode='posterior')


        post_logits = post_logits + adj_orig_dense * 2.0


        adj_sampled_soft = self.reparameterize(post_logits)


        adj_final = self.sparsify_graph(adj_sampled_soft, adj_orig_dense)


        p_prior = torch.sigmoid(prior_logits)
        p_post = torch.sigmoid(post_logits)

        p_prior = torch.clamp(p_prior, 1e-6, 1.0 - 1e-6)
        p_post = torch.clamp(p_post, 1e-6, 1.0 - 1e-6)

        kl_div = p_post * (torch.log(p_post) - torch.log(p_prior)) + \
                 (1 - p_post) * (torch.log(1 - p_post) - torch.log(1 - p_prior))

        return adj_final, kl_div.mean()



class SDHC_Layer(nn.Module):
    def __init__(self, feature_dim, llm_dim):
        super(SDHC_Layer, self).__init__()


        self.hyper_gate = nn.Sequential(
            nn.Linear(llm_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, feature_dim),
            nn.Sigmoid()
        )


        self.lam = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, z_llm):
        gate = self.hyper_gate(z_llm)

        x_modulated = x + self.lam * (x * gate)
        return x_modulated



class UncertaintyHead(nn.Module):
    def __init__(self, in_dim):
        super(UncertaintyHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(x)



class LLM_GAT_GRN(nn.Module):
    def __init__(
            self,
            expr_dim,
            llm_dim,
            hidden_dims=[512, 256, 128],
            num_heads=[3, 3, 6],
            output_dim=1024,
            alpha=0.2,
            decoder_type='MLP',
            dropout=0.2,
            num_nodes=500,
            device='cuda',
            top_k=30,
            sparsify_mode='topk',
            edge_threshold=0.7
    ):
        super(LLM_GAT_GRN, self).__init__()
        self.decoder_type = decoder_type
        self.dropout = dropout
        self.device = device
        self.output_dim = output_dim
        self.num_nodes = num_nodes

        # 1. BVGG
        self.bvgg = BVGG_Module(
            llm_dim=llm_dim,
            expr_dim=expr_dim,
            num_nodes=num_nodes,
            device=device,
            top_k=top_k,
            sparsify_mode=sparsify_mode,
            edge_threshold=edge_threshold
        )


        self.sdhc1 = SDHC_Layer(expr_dim, llm_dim)
        self.gat1 = DenseGATConv(expr_dim, hidden_dims[0], heads=num_heads[0], concat=True, dropout=dropout)
        dim1 = hidden_dims[0] * num_heads[0]


        self.sdhc2 = SDHC_Layer(dim1, llm_dim)
        self.gat2 = DenseGATConv(dim1, hidden_dims[1], heads=num_heads[1], concat=True, dropout=dropout)
        dim2 = hidden_dims[1] * num_heads[1]


        self.sdhc3 = SDHC_Layer(dim2, llm_dim)
        self.gat3 = DenseGATConv(dim2, hidden_dims[2], heads=num_heads[2], concat=False, dropout=dropout)
        dim3 = hidden_dims[2]


        self.out_proj = nn.Linear(dim3, output_dim)


        self.align_proj = nn.Linear(output_dim, llm_dim)
        self.uncertainty = UncertaintyHead(output_dim)


        self.tf_linear = nn.Linear(output_dim, output_dim)
        self.target_linear = nn.Linear(output_dim, output_dim)

        if self.decoder_type == "MLP":
            self.mlp = nn.Sequential(
                nn.Linear(2 * output_dim, output_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(output_dim, output_dim // 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(output_dim // 2, 1),
            )

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def encode(self, x_expr, adj_orig_dense, z_llm):

        adj_sampled, kl_loss = self.bvgg(z_llm, x_expr, adj_orig_dense)


        x = x_expr.unsqueeze(0)
        adj = adj_sampled.unsqueeze(0)


        x_feat = self.sdhc1(x_expr, z_llm).unsqueeze(0)
        x = self.gat1(x_feat, adj)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)


        x_feat = self.sdhc2(x.squeeze(0), z_llm).unsqueeze(0)
        x = self.gat2(x_feat, adj)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)


        x_feat = self.sdhc3(x.squeeze(0), z_llm).unsqueeze(0)
        x = self.gat3(x_feat, adj)
        x = F.elu(x)


        x_final = x.squeeze(0)
        h_final = self.out_proj(x_final)


        log_var = self.uncertainty(h_final)
        h_aligned = self.align_proj(h_final)

        return h_final, h_aligned, log_var, kl_loss

    def decode(self, h, pair_index):
        tf_out = F.elu(self.tf_linear(h))
        tg_out = F.elu(self.target_linear(h))

        a = tf_out[pair_index[:, 0]]
        b = tg_out[pair_index[:, 1]]

        if self.decoder_type == "dot":
            return (a * b).sum(dim=1, keepdim=True), a, b
        if self.decoder_type == "cosine":
            return F.cosine_similarity(a, b, dim=1).view(-1, 1), a, b
        if self.decoder_type == "MLP":
            return self.mlp(torch.cat([a, b], dim=1)), a, b

        return None, None, None

    def forward(self, x_expr, adj_orig_dense, z_llm, pair_index):
        node_emb, h_aligned, log_var, kl_loss = self.encode(x_expr, adj_orig_dense, z_llm)
        pred, emb_tf, emb_tg = self.decode(node_emb, pair_index)
        return pred, h_aligned, log_var, kl_loss