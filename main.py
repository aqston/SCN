import torch
import numpy as np
import matplotlib.pyplot as plt
from scn_model import SCN
from scn_trainer import SCNTrainer


def main():
    # 1. 准备数据 (DB1 函数)
    def target_function(x):
        return (0.2 * np.exp(-(10 * x - 4) ** 2) +
                0.5 * np.exp(-(80 * x - 40) ** 2) +
                0.3 * np.exp(-(80 * x - 20) ** 2))

    # 生成 2000 个训练样本 (数据量稍微大一点体现 GPU 优势)
    N_SAMPLES = 1000
    X_train_np = np.random.uniform(0, 1, (N_SAMPLES, 1))
    y_train_np = target_function(X_train_np)

    # 测试数据 (用于画图)
    X_test_np = np.linspace(0, 1, 500).reshape(-1, 1)
    y_test_np = target_function(X_test_np)

    # 2. 实例化模型 (会自动检测 GPU)
    # 我们设置最大 100 个节点，容忍误差 0.01
    model = SCN(max_nodes=100)

    # 3. 实例化训练器
    trainer = SCNTrainer(model, T_max=100)

    # 4. 开始训练
    # 注意：我们直接传 numpy 数组，trainer 内部会帮我们转 GPU
    trainer.train(X_train_np, y_train_np, tolerance=0.01)

    # 5. 预测与展示
    # 简单的预测函数
    def predict(model, X_np):
        # 转 Tensor 进 GPU
        X = torch.from_numpy(X_np).float().to(model.device)

        # 重建 H 矩阵
        h_list = []
        for i in range(len(model.W)):
            h = model.sigmoid(torch.matmul(X, model.W[i]) + model.b[i])
            h_list.append(h)

        H = torch.cat(h_list, dim=1)
        y_pred = torch.matmul(H, model.Beta)

        # 转回 CPU 方便画图
        return y_pred.cpu().detach().numpy()

    y_pred = predict(model, X_test_np)

    # 画图
    plt.figure(figsize=(10, 6))
    plt.plot(X_test_np, y_test_np, 'r-', linewidth=2, label='True Function')
    plt.plot(X_test_np, y_pred, 'b--', linewidth=2, label='SCN-III (GPU) Prediction')
    plt.scatter(X_train_np, y_train_np, s=5, c='gray', alpha=0.3, label='Training Data')
    plt.title(f'SCN Result (Nodes: {len(model.W)})')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()