import os

from Seg.Seg_build_BiSeNet import BiSeNet
import torch
import torch.nn as nn

def selectHalfFeatureRand(input_tensor, N):
    # 获取输入张量的通道数
    num_channels = input_tensor.size(1)
    # 计算要选择的特征图数量
    selected_channels = num_channels // N
    # 使用torch.randperm生成一个随机排列索引
    random_indices = torch.randperm(num_channels)[:selected_channels]
    # 从输入张量中选择指定数量的特征图
    selected_features = input_tensor[:, random_indices, :, :]
    return selected_features


def selectNFeatureMapByImportant(data, N):
    # 计算通道的重要程度（这里采用通道的平均值作为重要程度）
    channel_mean = torch.mean(data, dim=(2, 3))  # 形状为(2, 1024)

    # 找到最重要的N个通道的索引
    top_channels = torch.topk(channel_mean, k=N, dim=1)[1]  # 形状为(2, N)
    # 生成向量形式的索引
    indices = torch.arange(data.shape[1], device=top_channels.device).unsqueeze(
        0)  # 形状为(1, 1024)，确保与top_channels张量在相同的设备上
    # 使用索引向量提取最重要的48个通道并保持原始形状
    output = torch.index_select(data, dim=1, index=indices.squeeze(0)[top_channels.flatten()]).view(
        top_channels.shape[0], -1, data.shape[2], data.shape[3])
    output = output.to('cpu')
    output = torch.index_select(output, dim=1, index=torch.arange(N))

    return output


def changeIrTo3Chanel(image_ir):
    rgb_tensor = image_ir.repeat(1, 3, 1, 1)
    return rgb_tensor


class LoadSegFeature:
    _vis_model = None
    _ir_model = None

    def __init__(self, image_vis_ycrcb, image_ir):
        self.image_vis_ycrcb = image_vis_ycrcb
        self.image_ir = changeIrTo3Chanel(image_ir)

        # ------------------ 加载模型只执行一次 ------------------
        if LoadSegFeature._vis_model is None:
            print("Initializing segmentation models... (only once)")
            visModel = BiSeNet(12, "resnet101")
            irModel = BiSeNet(12, "resnet101")

            # 冻结参数
            for param in visModel.parameters():
                param.requires_grad = False
            for param in irModel.parameters():
                param.requires_grad = False

            # 设置 eval 模式（禁用 BN/Dropout 的训练行为）
            visModel.eval()
            irModel.eval()

            # 移除 DataParallel —— 单卡更快
            if torch.cuda.is_available():
                visModel = visModel.cuda()
                irModel = irModel.cuda()

            # 保存全局实例
            LoadSegFeature._vis_model = visModel
            LoadSegFeature._ir_model = irModel

        self.visSegModel = LoadSegFeature._vis_model
        self.irSegModel = LoadSegFeature._ir_model

        # ------------------ 前向一次，提取所有特征 ------------------
        with torch.no_grad():  # 禁用梯度计算，提高速度 & 降低显存
            _ = self.visSegModel(self.image_vis_ycrcb)
            _ = self.irSegModel(self.image_ir)

        # 缓存特征，避免每次重复访问 .module
        self._vis_f1 = self.visSegModel.firstFeature[0][0]
        self._vis_f2 = self.visSegModel.secondFeature[0][0]
        self._vis_f3 = self.visSegModel.thirdFeature[0][0]
        self._vis_f4 = self.visSegModel.fourthFeature[0][0]

        self._ir_f1 = self.irSegModel.firstFeature[0][0]
        self._ir_f2 = self.irSegModel.secondFeature[0][0]
        self._ir_f3 = self.irSegModel.thirdFeature[0][0]
        self._ir_f4 = self.irSegModel.fourthFeature[0][0]

    # ------------------ 直接返回缓存的特征 ------------------
    def getVisFeature1(self): return self._vis_f1
    def getVisFeature2(self): return self._vis_f2
    def getVisFeature3(self): return self._vis_f3
    def getVisFeature4(self): return self._vis_f4

    def getIrFeature1(self): return self._ir_f1
    def getIrFeature2(self): return self._ir_f2
    def getIrFeature3(self): return self._ir_f3
    def getIrFeature4(self): return self._ir_f4




