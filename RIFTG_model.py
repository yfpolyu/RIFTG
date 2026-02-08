import torch
import torch.nn as nn

from dynamic_adj import adjacent_dynamic
from robust_adj import adjacent_robust
from HMSE import Hmessage
from HMSE import Euc_distance

class FTGNN(nn.Module):
    def __init__(self,in_dim,d_model):
        super(FTGNN, self).__init__()

        self.dynamic_adj=adjacent_dynamic(d_model)
        self.robust_adj=adjacent_robust(d_model)
        self.message=Hmessage(in_dim)

        self.fc1 = nn.Linear(d_model, 1)
        self.fc2 = nn.Linear(in_dim, 1)

    def forward(self,x,adj,S,fault_num,alpha,thres):
        static_adj=adj
        dynamic_adj=self.dynamic_adj(torch.mean(x,dim=0), alpha)
        robust_adj=self.robust_adj(torch.mean(x,dim=0),fault_num)

        FT_adj=static_adj+dynamic_adj+robust_adj

        node_feature=self.message(x,FT_adj,S,thres)

        out1 = self.fc1(node_feature).squeeze(-1)
        out2 = self.fc2(out1)

        return out2

if __name__=="__main__":
    data = torch.randn(20, 13, 40)
    fault_num=torch.tensor([0,1,2])
    node_num = torch.arange(0, data.size()[1])
    mask = ~torch.isin(node_num, fault_num)
    normal_num = node_num[mask]
    S = Euc_distance(data, data, normal_num)
    S=torch.from_numpy(S).float()
    adj = torch.randn(data.size()[1],data.size()[1])
    threshold=0.5
    alpha=0.1
    model=FTGNN(data.size()[1],data.size()[2])
    result=model(data,adj,S,fault_num,alpha,threshold)
    print(result, result.size())