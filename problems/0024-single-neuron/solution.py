import torch
import torch.nn.functional as F

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> tuple[list[float], float]:
    # 1. 把普通 Python 列表装进 PyTorch 专用的小数表格（张量 Tensor）里
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    
    # 2. 算总分：z = Xw + b
    z = torch.matmul(X, w) + bias
    
    # 3. 算概率：直接调用现成的 Sigmoid
    probs = torch.sigmoid(z)
    
    # 4. 算均方误差 MSE
    mse = F.mse_loss(probs, y)
    
    # 5. 把结果从 PyTorch 表格倒回普通 Python 数字，并保留 4 位小数
    probs_rounded = []
    for p in probs.tolist():
        probs_rounded.append(round(p, 4))
        
    mse_rounded = round(mse.item(), 4)
    
    return probs_rounded, mse_rounded