from copulas.multivariate import GaussianMultivariate
import numpy as np

# 示例数据
np.random.seed(0)
x = np.random.normal(loc=0, scale=1, size=1000)
y = np.random.normal(loc=0, scale=1, size=1000)
z = np.random.normal(loc=0, scale=1, size=1000)
# 创建Copula模型
copula = GaussianMultivariate()
data = np.column_stack((x, y,z))

# 拟合数据到Copula模型中
copula.fit(data)

# 计算两个变量之间的依赖性
dependence = copula.covariance
print("Dependence matrix:")
print(dependence)
