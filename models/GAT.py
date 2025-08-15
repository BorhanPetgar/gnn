import torch
from torch import Tensor, nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 heads: int = 1,
                 concat: bool=True,
                 drop_out: float = 0.6,
                 negative_slope: float = 0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.concat = concat
        self.drop_out = drop_out
        self.negative_slope = negative_slope

        self.W = nn.Linear(in_features, out_features * heads)
        self.a = nn.Parameter(torch.empty(heads, 2*out_features, 1)) # [K, 2*F', 1]
        
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)
        
        self.drop_out = nn.Dropout(self.drop_out)
        self.leaky_relu = nn.LeakyReLU(self.negative_slope)

    def forward(self, h, edge_index):
        N = h.size(0)  # Number of nodes
        # h.shape = [#nodes, in_features]
        Wh = self.W(h) # [#nodes, in_features] @ [in_features, out_features * heads] = [#nodes, out_features * heads]
        Wh = Wh.view(-1, self.heads, self.out_features) # [#nodes, heads, out_features]
        
        src, dst = edge_index # edge_index.shape = [2, E]
        Wh_src, Wh_dst = Wh[src], Wh[dst] # both are: [E, heads, out_features]
        
        Wh_cat = torch.cat([Wh_dst, Wh_src], dim=-1) # [E, heads, 2 * out_features]
        Wh_cat_permuted = Wh_cat.permute(1, 0, 2) # [heads, E, 2 * out_features]
        
        # Wh_cat_permuted @ a => [heads, E, 2 * out_features] @ [heads, 2*out_features, 1]
        # => [heads, E, 1]
        e = torch.matmul(Wh_cat_permuted, self.a) # [heads, E, 1]
        e = e.permute(1, 0, 2).squeeze(-1) # [E, heads]
        e = self.leaky_relu(e)
        
                # Normalize per target node (Math: α_ij = softmax(e_ij) over j ∈ N(i))
        max_e = torch.zeros(N, self.heads, device=e.device)  # [N, K]
        max_e = max_e.scatter_reduce(0, dst.unsqueeze(-1).expand(-1, self.heads), e, reduce='amax')  # [N, K]
        e = e - max_e[dst]  # [E, K] (subtract max per target for stability)
        exp_e = e.exp()  # [E, K]

        # Sum of exp(e_ij) per target node
        sum_exp_e = torch.zeros(N, self.heads, device=e.device)  # [N, K]
        sum_exp_e = sum_exp_e.scatter_add(0, dst.unsqueeze(-1).expand(-1, self.heads), exp_e)  # [N, K]
        alpha = exp_e / (sum_exp_e[dst] + 1e-16)  # [E, K] (Math: α_ij)
        alpha = self.drop_out(alpha)
        
        out = torch.zeros_like(Wh)
        out.scatter_add_(
            dim=0,
            index=dst.unsqueeze(-1).unsqueeze(-1).expand(-1, self.heads, self.out_features),
            src=Wh_src * alpha.unsqueeze(-1)
        )
        
        if self.concat:
            out = out.view(-1, self.heads * self.out_features)
        else:
            out = out.mean(dim=1)
            
        return out
    
class GAT(nn.Module):
    def __init__(self, dim_in, dim_h, dim_out, heads=8):
        super(GAT, self).__init__()
        self. gat1 = GATLayer(dim_in, dim_h, heads, concat=True)
        self. gat2 = GATLayer(dim_h * heads, dim_out, 1, concat=False)

    def forward(self, x, edge_index):
        h = F.dropout(x, p=0.6, training=self.training)
        h = self.gat1(h, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=0.6, training=self.training)
        h = self.gat2(h, edge_index)
        return F.log_softmax(h, dim=1)
    
    
if __name__ == '__main__':
    k = 8; f=32; e=100; N = 50; in_feat = 1024; out_feat = 64
    h = torch.rand(N, in_feat)
    edge_index = torch.randint(0, N, (2, 10))
    src, dst = edge_index
    # print(dst.shape)
    # print(dst.unsqueeze(-1).unsqueeze(-1).expand(-1, k, out_feat).shape)
    # print(dst)
    # print(dst.unsqueeze(-1).unsqueeze(-1).expand(-1, k, out_feat))
    # exit()
    # print(edge_index)
    # a = torch.rand(k, 2*f, 1)
    # b = torch.rand(e, k,e 2*f)
    # ans = torch.matmul(b, a)
    # print(ans.shape)
    gat1 = GATLayer(in_feat, out_feat, k)
    out = gat1(h, edge_index)
    print(out.shape)
    
    gat2= GATLayer(in_feat, out_feat, k, concat=False)
    out = gat2(h, edge_index)
    print(out.shape)