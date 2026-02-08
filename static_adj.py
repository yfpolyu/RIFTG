import numpy as np
from scipy.spatial.distance import cdist
import scipy.sparse as sp
import torch
from copulas.multivariate import GaussianMultivariate

def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)

    return mx

def adj_matrix(data):
    copula = GaussianMultivariate()
    copula.fit(data)
    dependence_one = copula.covariance
    dist_matrix_temp=np.abs(dependence_one)
    dist_matrix_norm = normalize(dist_matrix_temp)

    return dist_matrix_norm

if __name__=="__main__":
    data = np.random.randn(2000,13)
    threshold=0.5
    result = adj_matrix(data)
    np.fill_diagonal(result, 0)
    # result=torch.from_numpy(result)
    # result.fill_diagonal_(fill_value=0)
    print(result)