import torch
import torch.nn.functional as F
import torch.nn as nn


def cross_entropy(input, target, weight=None, reduction='mean', ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.long()                      # (bs,1,256,256)   input = (bs,2,256,256)
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)   # (bs,256,256)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear',align_corners=True)

    return F.cross_entropy(input=input, target=target, weight=weight,
                           ignore_index=ignore_index, reduction=reduction)


def balanced_cross_entropy(input, target, weight=None, ignore_index=255):
    """
    类别均衡的交叉熵损失，暂时只支持2类
    TODO: 扩展到多类C>2
    """
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)

    # print('target.sum',target.sum())
    pos = (target == 1).float()
    neg = (target == 0).float()
    pos_num = torch.sum(pos) + 0.0000001
    neg_num = torch.sum(neg) + 0.0000001
    # print(pos_num)
    # print(neg_num)
    target_pos = target.float()
    target_pos[target_pos != 1] = ignore_index  # 忽略不为正样本的区域
    target_neg = target.float()
    target_neg[target_neg != 0] = ignore_index  # 忽略不为负样本的区域

    # print('target.sum',target.sum())

    loss_pos = cross_entropy(input, target_pos, weight=weight, reduction='sum', ignore_index=ignore_index)
    loss_neg = cross_entropy(input, target_neg, weight=weight, reduction='sum', ignore_index=ignore_index)
    # print(loss_neg, loss_pos)
    loss = 0.5 * loss_pos / pos_num + 0.5 * loss_neg / neg_num
    # loss = (loss_pos + loss_neg)/ (pos_num+neg_num)
    return loss


if __name__ == "__main__":
    y_pred = torch.rand((8, 2, 256, 256))
    y_true = torch.rand((8, 1, 256, 256))

    test = cross_entropy(y_pred, y_true, weight=None, reduction='mean', ignore_index=255)
    test2 = balanced_cross_entropy(y_pred, y_true, weight=None, ignore_index=255)
    # print(test)
    print(test2)
