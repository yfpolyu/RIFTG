import numpy as np
from scipy.spatial.distance import cdist
import scipy.sparse as sp
import torch

def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

def adj_matrix(A, B):
    A = np.transpose(A, [0, 2, 1])
    B = np.transpose(B, [0, 2, 1])
    Euc_distance_all = np.zeros((A.shape[1], B.shape[1]))
    for i in range (A.shape[0]):
        Euc_distance_one = cdist(A[i,:,:],B[i,:,:],metric='euclidean')
        Euc_distance_all = Euc_distance_all + Euc_distance_one
    dist_distance=Euc_distance_all / A.shape[0]
    sigma = np.std(dist_distance)
    dist_matrix_temp = np.exp(-(dist_distance ** 2 / (sigma) ** 2))
    dist_matrix_norm = normalize(dist_matrix_temp)

    return dist_matrix_norm

if __name__=="__main__":
    data = np.random.randn(2000,40, 13)
    threshold=0.5
    result = adj_matrix(data, data)
    result=torch.from_numpy(result)
    result.fill_diagonal_(fill_value=0)
    print(result)