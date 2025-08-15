# !pip install torch_geometric 
import torch_geometric
from torch_geometric.datasets import Planetoid
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def accuracy(y_pred, y_true):
    """Calculate accuracy."""
    return torch.sum(y_pred == y_true) / len(y_true)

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
    def __init__(self, dim_in, dim_h, dim_out, heads):
        super(GAT, self).__init__()
        self. gat1 = GATLayer(dim_in, dim_h, heads, concat=True)
        self. gat2 = GATLayer(dim_h * heads, dim_out, heads, concat=False)

    def forward(self, x, edge_index):
        h = F.dropout(x, p=0.6, training=self.training)
        h = self.gat1(h, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=0.6, training=self.training)
        h = self.gat2(h, edge_index)
        return F.log_softmax(h, dim=1)
    
    
    def fit(self, data, epochs):
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=0.005, weight_decay=5e-4)  # Adjusted to GAT paper

        self.train()
        best_val_acc = 0
        patience = 100
        counter = 0
        for epoch in range(epochs + 1):
            optimizer.zero_grad()
            out = self(data.x, data.edge_index)  # [N, num_classes]
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            acc = accuracy(out[data.train_mask].argmax(dim=1), data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            # Validation
            with torch.no_grad():
                self.eval()
                val_out = self(data.x, data.edge_index)
                val_loss = criterion(val_out[data.val_mask], data.y[data.val_mask])
                val_acc = accuracy(val_out[data.val_mask].argmax(dim=1), data.y[data.val_mask])
                self.train()

            if epoch % 20 == 0:
                print(f'Epoch {epoch:>3} | Train Loss: {loss:.3f} | Train Acc: {acc*100:>5.2f}% | Val Loss: {val_loss:.2f} | Val Acc: {val_acc*100:.2f}%')

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                counter = 0
                torch.save(self.state_dict(), 'best_model.pt')
            else:
                counter += 1
                if counter >= patience:
                    print(f'Early stopping at epoch {epoch}')
                    break

    @torch.no_grad()
    def test(self, data):
        self.eval()
        self.load_state_dict(torch.load('best_model.pt'))
        out = self(data.x, data.edge_index)
        acc = accuracy(out.argmax(dim=1)[data.test_mask], data.y[data.test_mask])
        return acc


if __name__ == '__main__':
    dataset = Planetoid(root=".", name="Cora")
    data = dataset[0]
    # Create the Vanilla GNN model
    gat = GAT(dataset.num_features, 32, dataset.num_classes, 8)
    print(gat)

    # Train
    gat.fit(data, epochs=100)

    # Test
    acc = gat.test(data)
    print(f'GAT test accuracy: {acc*100:.2f}%')