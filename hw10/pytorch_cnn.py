import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

class FCNet(nn.Module):
    def __init__(self):
        super(FCNet, self).__init__()
        self.fc = nn.Linear(in_features=28 * 28,
                            out_features=1000)
        self.fc2 = nn.Linear(in_features=1000, out_features=10) 
        self.fc3 = nn.Linear(in_features=500, out_features=10) 
        self.fc4 = nn.Linear(in_features=100, out_features=10) 

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        x = F.relu(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(in_channels=1,
                              out_channels=10,
                              kernel_size=10,
                              stride=2,
                              padding=1)
        self.fc = nn.Linear(in_features=28 * 28 * 32 // (2 * 2),
                            out_features=10)

    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        output = F.log_softmax(x, dim=1)
        return output

class MyNet(nn.Module):
    def __init__(self):
        super(MyNet, self).__init__()
        self.conv = nn.Conv2d(in_channels=1,
                              out_channels=10,
                              kernel_size=3,
                              stride=2,
                              padding=1)
        self.conv2 = nn.Conv2d(in_channels=10,
                              out_channels=20,
                              kernel_size=2,
                              stride=1,
                              padding=1)
        self.fc = nn.Linear(in_features=20 * 15 * 15,
                            out_features=10)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.relu(self.conv2(x))
        # print("After conv:", x.shape)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        output = F.log_softmax(x, dim=1)
        return output

'''
class MyNet(nn.Module):
    def __init__(self):
        super(MyNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1,
                               out_channels=128, 
                               kernel_size=3, 
                               padding=1)
        self.conv2 = nn.Conv2d(in_channels=128, 
                               out_channels=256, 
                               kernel_size=3, 
                               padding=1)
        self.conv3 = nn.Conv2d(in_channels=256, 
                               out_channels=512, 
                               kernel_size=3, 
                               padding=1)
        self.pool = nn.MaxPool2d((2, 2))
        self.fc1 = nn.Linear(in_features=512 * 3 * 3, out_features=256)
        self.fc2 = nn.Linear(in_features=256, out_features=10)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        # print("After pool3:", x.shape)
        x = torch.flatten(x, start_dim=1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)

        return output
'''


class FinetuneNet(nn.Module):
    """
    Experiment with all possible settings mentioned in the CW page
    """
    def __init__(self, load_pretrained=False):
        super().__init__()
        if load_pretrained:
            # only during training, not in BRUTE
            self.model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            # used during evaluation in BRUTE - no weights downloads here!
            self.model = torchvision.models.resnet50()
        self.model.fc = nn.Linear(in_features=self.model.fc.in_features, out_features=10)

    def forward(self, x):
        return self.model(x)

def classify(model, x):
    """
    :param model:    network model object
    :param x:        (batch_size, 1, 28, 28) tensor - batch of images to classify

    :return labels:  (batch_size, ) torch tensor with class labels
    """

    with torch.no_grad():
      predictions = model(x)
      labels = torch.argmax(predictions, dim=1)

    return labels


if __name__ == '__main__':
    pass
