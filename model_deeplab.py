import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

def get_model(num_classes):
    # Load pretrained weights correctly
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)

    # Replace classifier with new head for our number of classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    return model
