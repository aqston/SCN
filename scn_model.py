import torch
import torch.nn as nn

class SCN:
    def __init__(self,max_nodes=100, lambdas=None, r_sequence=None, device=None):
        self.max_nodes = max_nodes #
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu") #gpu加速
        self.lambdas=lambdas if lambdas else [0.5, 1, 5, 10, 30, 50, 100, 150, 200]
        self.r_sequence = r_sequence if r_sequence else [1 - 10 ** (-k) for k in range(1, 10)]
        self.W =[]
        self.b =[]
        self.Beta = None  # 输出权重 (是一个大的 Tensor)
    def sigmoid(self,x):
        return 1 / (1 + torch.exp(-x))
    def calculate_xi(self, e_current, h_candidate, r):
        # 1. 计算相关性: e^T * h
        # PyTorch 中矩阵乘法用 torch.matmul 或 @，转置用 .t()
        correlation = torch.matmul(e_current.t(), h_candidate)

        # 2. 节点能量: h^T * h
        h_norm_sq = torch.matmul(h_candidate.t(), h_candidate)

        # 3. 残差能量: sum(e^2)
        # dim=0 表示沿第0维(样本维)求和
        e_norm_sq = torch.sum(e_current ** 2, dim=0)

        # 4. 计算 xi
        term1 = (correlation ** 2) / h_norm_sq

        # view(-1, 1) 相当于 numpy 的 reshape(-1, 1)，确保维度匹配
        term2 = (1 - r) * e_norm_sq.view(-1, 1)

        return term1 - term2


