import torch
import time
import numpy as np

class SCNTrainer:
    def __init__(self,model,T_max=200):
        self.model = model
        self.T_max = T_max
        self.device = model.device

    def _find_best_node(self,X,e_current, r):
        n_features = X.shape[1]
        best_score = -float('inf')
        best_params = None
        for lambda_val in self.model.lambdas:
            for _ in range(self.T_max):
                # [cite_start]1. 在 GPU 上直接生成随机参数 [cite: 330-332]
                # torch.rand 生成 [0, 1)，我们需要映射到 [-lambda, lambda]
                w = (torch.rand(n_features, 1, device=self.device) * 2 - 1) * lambda_val
                b = (torch.rand(1, device=self.device) * 2 - 1) * lambda_val

                # 2. 计算激活输出
                h = self.model.sigmoid(torch.matmul(X, w) + b)

                # 3. 调用模型的"面试官"计算 xi
                xi = self.model.calculate_xi(e_current, h, r)

                # [cite_start]4. 检查约束: min(xi) >= 0 [cite: 173]
                if torch.min(xi) >= 0:
                    score = torch.sum(xi).item()  # 转回 python float 比较大小
                    if score > best_score:
                        best_score = score
                        # 保存参数副本，防止被后续循环覆盖
                        best_params = (w.clone(), b.clone(), h.clone())

            # 贪心策略：一旦在当前范围找到合格节点，直接返回
            if best_params is not None:
                return best_params

        return None

    def train(self, X_train, y_train, tolerance=0.001):
        """
        SC-III 训练主流程 (全参数更新)
        """
        # 1. 数据搬运：确保数据在 GPU 上
        if isinstance(X_train, np.ndarray):
            X = torch.from_numpy(X_train).float().to(self.device)
            y = torch.from_numpy(y_train).float().to(self.device)
        else:
            X, y = X_train.to(self.device), y_train.to(self.device)

        e_current = y.clone()

        # 隐含层输出矩阵 H (初始化为空)
        H_current = torch.zeros(X.shape[0], 0, device=self.device)

        # 监督参数 r 的指针
        r_idx = 0
        r = self.model.r_sequence[r_idx]

        print(f"开始 GPU 训练... 设备: {self.device}")
        start_time = time.time()

        # 主循环
        while len(self.model.W) < self.model.max_nodes:
            # 计算 RMSE (保留 item() 方便打印)
            rmse = torch.sqrt(torch.mean(e_current ** 2)).item()

            if rmse <= tolerance:
                print(f"训练完成! 节点数: {len(self.model.W)}, RMSE: {rmse:.6f}")
                break

            # 2. 寻找新节点
            node_data = self._find_best_node(X, e_current, r)

            if node_data is None:
                # 找不到节点，放宽 r
                if r_idx < len(self.model.r_sequence) - 1:
                    r_idx += 1
                    r = self.model.r_sequence[r_idx]
                    print(f"调整约束参数 r 到: {r:.6f}")
                    continue
                else:
                    print("无法找到有效节点，停止训练。")
                    break

            w_new, b_new, h_new = node_data

            # 3. 更新模型结构
            self.model.W.append(w_new)
            self.model.b.append(b_new)

            # 拼接 H 矩阵 (torch.cat 对应 numpy.hstack)
            H_current = torch.cat((H_current, h_new), dim=1)

            # ==========================================
            # 核心算法 (SC-III): 计算伪逆更新 Beta
            # [cite_start]Beta = pinv(H) * y [cite: 269-286]
            # ==========================================
            self.model.Beta = torch.linalg.pinv(H_current) @ y

            # 4. 更新残差 e = y - H * Beta
            e_current = y - torch.matmul(H_current, self.model.Beta)

            if len(self.model.W) % 10 == 0:
                print(f"Nodes: {len(self.model.W)}, RMSE: {rmse:.6f}, Time: {time.time() - start_time:.2f}s")
