import torch.nn.functional as F
import torch
import torch.nn as nn

class adjacent_dynamic(nn.Module):
    def __init__(self,in_dim):
        super(adjacent_dynamic, self).__init__()
        self.in_dim = in_dim
        self.weight1 = nn.Parameter(torch.FloatTensor(self.in_dim, self.in_dim), requires_grad=True)
        self.weight2 = nn.Parameter(torch.FloatTensor(self.in_dim, self.in_dim), requires_grad=True)
        nn.init.xavier_uniform_(self.weight1.data, gain=0.414)
        nn.init.xavier_uniform_(self.weight2.data, gain=0.414)

    def forward(self,x, alpha):
        x1=torch.randn(x.size()[0], x.size()[1])
        x2=torch.randn(x.size()[0], x.size()[1])
        M1 = F.tanh(alpha*(torch.matmul(x1, self.weight1)))
        M2 = F.tanh(alpha*(torch.matmul(x2, self.weight2)))
        A=F.relu(F.tanh(alpha*(torch.matmul(M1,M2.transpose(0,1))+torch.matmul(M2,M1.transpose(0,1)))))
        return A

if __name__=="__main__":
    data = torch.randn(20, 13, 40)
    data=torch.mean(data,dim=0)
    threshold=0.5
    alpha=0.1
    adj_micro=adjacent_dynamic(data.size()[1])
    result = adj_micro(data,alpha)
    print(result,result.size())



