from torch import nn
import torch
import torch.nn.functional as F


class VanillaGNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x, adjacency):
        x = self.linear(x)
        x = torch.mm(adjacency, x)
        return x
    
class VanillaGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.gnn1 = VanillaGNNLayer(input_dim, hidden_dim)
        self.gnn2 = VanillaGNNLayer(hidden_dim, output_dim)

    def forward(self, x, adjacency):
        h = self.gnn1(x, adjacency)
        h = torch.relu(h)
        h = self.gnn2(h, adjacency)
        return F.log_softmax(h, dim=1)

    def accuracy(self, y_pred, y_true):
        return torch.sum(y_pred == y_true) / len(y_true)

    def fit(self, data, epochs, adjacency):
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(),
        lr=0.01, weight_decay=5e-4)
        self.train()
        for epoch in range(epochs+1):
            optimizer.zero_grad()
            out = self(data.x, adjacency)

            loss = criterion(out[data.train_mask],
            data.y[data.train_mask])
            acc = self.accuracy(out[data.train_mask].
            argmax(dim=1), data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            if epoch % 20 == 0:
                val_loss = criterion(out[data.val_mask],
                data.y[data.val_mask])
                val_acc = self.accuracy(out[data.val_mask].
                argmax(dim=1), data.y[data.val_mask])
                print(f'Epoch {epoch:>3} | Train Loss:\
                {loss:.3f} | Train Acc: {acc*100:>5.2f}% | Val Loss:\
                {val_loss:.2f} | Val Acc: {val_acc*100:.2f}%')
                
    def test(self, data, adjacency):
        self.eval()
        out = self(data.x, adjacency)
        acc = self.accuracy(out.argmax(dim=1)[data.test_mask],
        data.y[data.test_mask])
        return acc