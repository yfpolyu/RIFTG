import torch.nn.functional as F
import torch
import torch.nn as nn

import numpy as np
from scipy.spatial.distance import cdist
import scipy.sparse as sp

def Euc_distance(A, B, normal_num):
    Euc_distance_all = np.zeros((A.shape[1], B.shape[1]))
    for i in range (A.shape[0]):
        Euc_distance_one = cdist(A[i,:,:],B[i,:,:],metric='euclidean')
        Euc_distance_all = Euc_distance_all + Euc_distance_one
    dist_distance1=Euc_distance_all / A.shape[0]
    dist_distance2=np.exp(-dist_distance1)
    np.fill_diagonal(dist_distance2, 0)
    dist_distance2[:,normal_num]=0
    return dist_distance2

class Hmessage(nn.Module):
    def __init__(self,in_dim):
        super(Hmessage, self).__init__()
        self.in_dim = in_dim
        self.W4 = nn.Parameter(torch.FloatTensor(self.in_dim, self.in_dim), requires_grad=True)
        self.W5 = nn.Parameter(torch.FloatTensor(self.in_dim, self.in_dim), requires_grad=True)
        nn.init.xavier_uniform_(self.W4.data, gain=0.414)
        nn.init.xavier_uniform_(self.W5.data, gain=0.414)

        self.tanh = nn.Tanh()

    def forward(self,x,adj,S,thres):
        adj[adj < thres] = 0
        adj.fill_diagonal_(fill_value=0)

        normal_feature = self.tanh(torch.matmul(torch.matmul(self.W4,adj),x))
        fault_feature = self.tanh(torch.matmul(torch.matmul(self.W5,S),x))
        H=normal_feature-fault_feature
        lamda=torch.var(H)/(torch.var(H)+torch.var(x))
        feature_new=H*lamda+(1-lamda)*x
        return feature_new

if __name__=="__main__":
    data = torch.randn(20, 13, 40)
    # data=torch.mean(data,dim=0)
    fault_num=torch.tensor([0,1,2])
    node_num = torch.arange(0, data.size()[1])
    mask = ~torch.isin(node_num, fault_num)
    normal_num = node_num[mask]
    S=Euc_distance(data,data,normal_num)
    S=torch.from_numpy(S).float()
    adj = torch.randn(data.size()[1],data.size()[1])
    threshold=0.5
    alpha=0.1
    mess_function=Hmessage(data.size()[1])
    result = mess_function(data,adj,S,threshold)
    print(result,result.size())



