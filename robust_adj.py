import torch.nn.functional as F
import torch
import torch.nn as nn

class adjacent_robust(nn.Module):
    def __init__(self,in_dim):
        super(adjacent_robust, self).__init__()
        self.in_dim = in_dim
        self.weight3 = nn.Parameter(torch.FloatTensor(self.in_dim, self.in_dim), requires_grad=True)
        nn.init.xavier_uniform_(self.weight3.data, gain=0.414)

    def forward(self, X, fault_num):
        X_min=X
        X_max=X
        fault_one=fault_num[0]
        fault_two = fault_num[1]
        fault_three = fault_num[2]
        # a=torch.min(X[fault_one, :])
        # b=X[fault_one, :]
        X_min[fault_one,:] = X[fault_one,:]-torch.min(X[fault_one,:])
        X_min[fault_two,:] = X[fault_two,:]-torch.min(X[fault_two,:])
        X_min[fault_three,:] = X[fault_three,:]-torch.min(X[fault_three,:])
        X_max[fault_one,:] = torch.max(X[fault_one,:])-X[fault_one,:]
        X_max[fault_two,:] = torch.max(X[fault_two,:])-X[fault_two,:]
        X_max[fault_three,:] = torch.max(X[fault_three,:])-X[fault_three,:]
        A,B = X_min,X_max.transpose(0,1)
        C=torch.matmul(A,self.weight3)
        D=torch.matmul(C,B)
        return D

if __name__=="__main__":
    data = torch.randn(20, 13, 40)
    data=torch.mean(data,dim=0)
    fault_num=torch.tensor([0,1,4])
    # node_num=torch.arange(0, data.size()[0])
    # mask=~torch.isin(node_num, fault_num)
    # normal_num = node_num[mask]
    alpha=0.1
    adj_micro=adjacent_robust(data.size()[1])
    result = adj_micro(data,fault_num)
    print(result,result.size())

