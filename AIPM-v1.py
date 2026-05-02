import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import ModuleList
import torch.nn.functional as F

"""
ARTIFICIAL INTELLIGENCE ASSET PRICING MODELS
@ Bryan T. Kelly
"""

class Multi_Heads_Attention(nn.Module):
    """
    多头注意力机制

    Parameters
    ----------
    char_num : int
        风险资产的特征数量
    head_num : int
        多头注意力机制的头数
    """
    def __init__(self, char_num: int = 10, head_num: int = 512):
        super(Multi_Heads_Attention, self).__init__()
        self.char_num = char_num
        self.head_num = head_num
        self.w_q = nn.Parameter(torch.normal(0, 1 / char_num, size = (char_num, char_num * head_num)))
        self.w_k = nn.Parameter(torch.normal(0, 1 / char_num, size = (char_num, char_num * head_num)))
        self.w_v = nn.Parameter(torch.normal(0, 1 / char_num, size = (char_num, char_num * head_num)))
    
    def forward(self, X: Tensor = None) -> Tensor:
        """
        Parameters
        ----------
        X : torch.Tensor
            风险资产的特征
        
        Returns
        -------
        A : torch.Tensor
            多头输出之和
        """
        q = X @ self.w_q
        k = X @ self.w_k
        v = X @ self.w_v

        q = q.view(-1, self.head_num, self.char_num)
        k = k.view(-1, self.head_num, self.char_num)
        v = v.view(-1, self.head_num, self.char_num)

        q = q.transpose(1, 0)
        k = k.permute(1, 2, 0)
        v = v.transpose(1, 0)
        
        att_score = q @ k
        att_score = F.softmax(att_score, dim = 2)

        A = torch.sum(att_score @ v, dim = 0)
        return A
    
class Linear(nn.Linear):
    """
    重写 nn.Linear 的参数初始化

    Parameters
    ----------
    in_features : int
        输出特征维度
    out_features : int
        输出特征维度
    """  
    def __init__(self, in_features: int = 10, out_features: int = 128):
        super(Linear, self).__init__(in_features, out_features)
        self.weight = nn.Parameter(torch.normal(0, 1 / out_features, size = (out_features, in_features)))
        self.bais = nn.Parameter(torch.Tensor([0] * out_features))
    
class Single_Transformer_Block(nn.Module):
    """
    单个 Transformer 模块

    Parameters
    ----------
    char_num : int
        风险资产的特征数量
    head_num : int
        多头注意力机制的头数
    hidden_size : int
        线性层（隐层）的输出维度
    """
    def __init__(self, char_num: int = 10, head_num: int = 512, hidden_size: int = 128):
        super(Single_Transformer_Block, self).__init__()
        self.attention_layer = Multi_Heads_Attention(char_num, head_num)
        linear_layer1 = Linear(char_num, hidden_size)
        self.linear_layer1 = nn.Sequential(linear_layer1, nn.Softplus())

        linear_layer2 = Linear(hidden_size, char_num)
        self.linear_layer2 = linear_layer2
    
    def forward(self, X: Tensor = None) -> Tensor:
        """
        Parameters
        ----------
        X : torch.Tensor
            风险资产的特征
        
        Returns
        -------
        Tao : torch.Tensor
            Transformer 模块的残差链接输出
        """
        A = self.attention_layer(X)
        A += X
        A_ = self.linear_layer1(A)
        Tao = self.linear_layer2(A_)
        Tao += A
        return Tao
    
class AIAPM(nn.Module):
    """
    AIAPM 人工智能资产定价模型

    Parameters
    ----------
    char_num : int
        风险资产的特征数量
    head_num : int
        多头注意力机制的头数
    hidden_size : int
        线性层（隐层）的输出维度
    n_block : int
        堆叠的 Transformer 模块数量
    """
    def __init__(self, char_num: int = 10, head_num: int = 512, hidden_size: int = 128, n_block = 5):
        super(AIAPM, self).__init__()
        self.Transformer = ModuleList(
            Single_Transformer_Block(char_num, head_num, hidden_size)
            for _ in range(n_block)
        )
        self.Lambda = nn.Parameter(torch.normal(0, 1 / char_num, size = (char_num, 1)))
    
    def forward(self, X: Tensor = None) -> Tensor:
        """
        Parameters
        ----------
        X : torch.Tensor
            风险资产的特征
        
        Returns
        -------
        w : torch.Tensor
            构成 SDF 随机贴现因子的投资组合权重向量
        """
        Tao = X
        for block in self.Transformer:
            # 堆叠多个 Transformer 模块的残差链接输出
            Tao = block(Tao)
        w: Tensor = Tao @ self.Lambda
        return w.squeeze(1)

class MSRR(nn.Module):
    """
    MSRR 最小化随机贴现因子的平方，利用该损失函数优化后的投资组合权重满足夏普比的最大化
    """
    def __init__(self):
        super(MSRR, self).__init__()
    def forward(self, w: Tensor = None, R: Tensor = None):
        """
        Parameters
        ----------
        w : torch.Tensor
            AIAPM 模型输出的权重向量
        R : torch.Tensor
            风险资产的收益向量
        """
        loss = (1 - w @ R.unsqueeze(1)) ** 2
        return loss
    
if __name__ == "__main__":

    model = AIAPM(char_num = 10, head_num = 6, hidden_size = 128, n_block = 5)
    x = torch.rand((5, 10))
    w = model(x)
    R = torch.randn(5)
    loss = MSRR()
    loss = loss(w, R)
    print(loss)